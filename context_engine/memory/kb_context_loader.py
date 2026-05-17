# context_engine/memory/kb_context_loader.py
"""
Knowledge Base Context Loader.

Loads resolved Knowledge Base entries from the Business Service for
injection into the AI context. Entries are resolved based on the
current request's scope (business, domain, project, document).

This loader is invoked as a parallel task alongside session memory
and business summaries during the pre-LLM phase.

Design Decisions:
  - Calls Business Service's /resolve HTTP endpoint for clean service boundaries
  - Falls back gracefully on timeout or error (KB context is enhancing, not critical)
  - Results are thin dicts (entry_id, entry_type, title, content, token_count, priority, scope)
  - Token budget enforcement happens at the Business Service level
"""

import asyncio
from typing import Optional, List, Dict, Any

import httpx

from context_engine.phases.post_llm.protocols import KBUsageTrackerProtocol
from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("context-engine.kb-loader")

# Default Business Service base URL (overridden via config)
_DEFAULT_BUSINESS_SERVICE_URL="http://localhost:8005"
_AUTO_APPLY_AMBIENT_ENTRY_TYPES=["policy", "style_guide", "terminology", "template_schema"]
_INTERNAL_SERVICE_KEY_HEADER="X-Internal-Service-Key"


class KBContextLoader(KBUsageTrackerProtocol):
	"""
	Loads resolved Knowledge Base entries for the current request context.

	Called in parallel with session memory and business resources during
	the pre-LLM phase. Fetches from Business Service's /resolve endpoint.

	Architecture:
		ParallelContextLoader
		  ├── _load_business_summaries()  ← existing
		  └── _load_kb_entries()          ← this loader
	"""
	
	def __init__(self, business_service_url: str = _DEFAULT_BUSINESS_SERVICE_URL,
				 internal_service_api_key: str = "", timeout: float = 2.0,
				 default_token_budget: int = 2000, auto_apply_token_budget: int = 900,
				 auto_apply_max_entries: int = 3, kb_usage_timeout: Optional[float] = None, ):
		"""
		Initialize the KB context loader.

		Args:
			business_service_url: Base URL of the Business Service API
			internal_service_api_key: Shared key for Business Service internal KB routes
			timeout: HTTP request timeout in seconds
			default_token_budget: Default max tokens for KB context
			auto_apply_token_budget: Token budget for detector-triggered ambient KB
			auto_apply_max_entries: Max auto-apply ambient entries to load
			kb_usage_timeout: Separate timeout for post-turn KB usage writes
		"""
		self.business_service_url=business_service_url.rstrip("/")
		self.internal_service_api_key=(internal_service_api_key or "").strip()
		self.timeout=timeout
		self.kb_usage_timeout=float(kb_usage_timeout or timeout)
		self.default_token_budget=default_token_budget
		self.auto_apply_token_budget=auto_apply_token_budget
		self.auto_apply_max_entries=max(1, min(int(auto_apply_max_entries or 3), 3))
	
	async def load_kb_entries(self, business_id: str, domain: Optional[str] = None, subdomain: Optional[str] = None,
							  project_id: Optional[str] = None, document_id: Optional[str] = None,
							  active_tools: Optional[List[str]] = None, token_budget: Optional[int] = None,
							  entry_ids: Optional[List[str]] = None, auto_apply_only: bool = False,
							  entry_types: Optional[List[str]] = None,
							  max_entries: Optional[int] = None, ) -> List[Dict[str, Any]]:
		"""
		Resolve and load applicable KB entries from the Business Service.

		This method calls the Business Service's /resolve endpoint, which
		handles scope resolution, priority sorting, and token budgeting.

		Args:
			business_id: Business identifier
			domain: Business domain
			subdomain: Business subdomain
			project_id: Current project ID (if in project context)
			document_id: Current document ID (if in document chat)
			active_tools: Currently active tool slugs
			token_budget: Max tokens for KB context
			entry_ids: Specific entry IDs to load (user-selected in Ask AI)
			auto_apply_only: If true, only load entries the user configured as auto-apply
			entry_types: Optional entry type allow-list
			max_entries: Optional max entries cap

		Returns:
			List of resolved KB entry dicts with content loaded, within token budget.
			Returns empty list on error (graceful degradation).
		"""
		resolve_url=(f"{self.business_service_url}/v1/business/{business_id}"
					 f"/knowledge-base/resolve")
		
		payload={"domain": domain, "subdomain": subdomain, "project_id": project_id, "document_id": document_id,
				 "active_tools": active_tools or [], "token_budget": token_budget or self.default_token_budget,
				 "entry_ids": entry_ids or [], "auto_apply_only": auto_apply_only,
				 "entry_types": entry_types or [], }
		if max_entries is not None:
			payload["max_entries"]=max_entries
		
		max_retries=3
		retry_delay=0.5

		# Propagate trace_id for cross-service log correlation
		from shared_layer.logging import LogContext as _LogCtx
		trace_id = _LogCtx.get_dict().get("trace_id")
		outbound_headers = self._outbound_headers(trace_id=trace_id)

		for attempt in range(max_retries):
			try:
				# Add overall timeout extending per attempt to handle severe cold starts
				attempt_timeout=self.timeout * (attempt + 1)
				async with httpx.AsyncClient(timeout=attempt_timeout) as client:
					response=await client.post(resolve_url, json=payload, headers=outbound_headers)
					
					if response.status_code!=200:
						logger.warning("KB resolve returned non-200", status_code=response.status_code,
									   business_id=business_id, attempt=attempt, )
						return []
					
					data=response.json()
					entries=data.get("data", {}).get("entries", [])
					entries=self._filter_resolved_entries(entries=entries, entry_ids=entry_ids or [],
														  auto_apply_only=auto_apply_only,
														  entry_types=entry_types or [])
					
					if entries:
						logger.info(f"Loaded {len(entries)} KB entries "
									f"({data.get('data', {}).get('total_tokens', 0)} tokens)", business_id=business_id,
									domain=domain, entry_count=len(entries), )
					
					return entries
			
			except (httpx.TimeoutException, httpx.ConnectError) as e:
				if attempt < max_retries - 1:
					logger.info(f"KB resolve attempt {attempt + 1} failed ({type(e).__name__}), retrying...",
								business_id=business_id, )
					await asyncio.sleep(retry_delay)
					retry_delay*=2  # Exponential backoff
				else:
					logger.warning(f"KB resolve timed out/failed after {max_retries} attempts",
								   business_id=business_id, )
					return []
			
			except Exception as e:
				logger.warning(f"KB resolve failed critically: {e}", business_id=business_id, error=str(e), )
				return []
		
		return []

	async def load_auto_apply_ambient_entries(self, business_id: str, domain: Optional[str] = None,
											 subdomain: Optional[str] = None, project_id: Optional[str] = None,
											 document_id: Optional[str] = None,
											 active_tools: Optional[List[str]] = None,
											 token_budget: Optional[int] = None,
											 max_entries: Optional[int] = None, ) -> List[Dict[str, Any]]:
		"""
		Load ambient KB entries when the ContextPlan says KB may help.

		The default path stays conservative and only loads auto-apply entries.
		However, structural `template_schema` entries are allowed here when the
		detector has already identified a format/precedent-style query. This keeps
		auto-apply behavior targeted instead of making template injection globally
		ambient.
		"""
		return await self.load_kb_entries(business_id=business_id, domain=domain, subdomain=subdomain,
										  project_id=project_id, document_id=document_id,
										  active_tools=active_tools,
										  token_budget=token_budget or self.auto_apply_token_budget,
										  entry_ids=[], auto_apply_only=True,
										  entry_types=_AUTO_APPLY_AMBIENT_ENTRY_TYPES,
										  max_entries=max_entries or self.auto_apply_max_entries, )

	@staticmethod
	def _filter_resolved_entries(entries: List[Dict[str, Any]], entry_ids: List[str],
								 auto_apply_only: bool, entry_types: List[str]) -> List[Dict[str, Any]]:
		"""
		Defensively enforce selection semantics in CE as well as Business Service.

		This keeps rolling deploys safe: if an older Business Service ignores new
		resolve fields, CE still will not inject unselected or non-ambient entries.
		"""
		filtered=entries or []
		allowed_ids={str(entry_id).strip() for entry_id in entry_ids if str(entry_id).strip()}
		if allowed_ids:
			filtered=[entry for entry in filtered if entry.get("entry_id") in allowed_ids]

		if auto_apply_only:
			filtered=[entry for entry in filtered if entry.get("auto_apply") is True]

		allowed_types={str(entry_type) for entry_type in entry_types if str(entry_type)}
		if allowed_types:
			filtered=[entry for entry in filtered if entry.get("entry_type") in allowed_types]

		return filtered
	
	async def track_kb_usage(self, business_id: str, entry_ids: List[str]) -> None:
		"""Track post-LLM KB usage through the Business Service KB owner."""
		if not business_id:
			return
		clean_entry_ids=self._clean_entry_ids(entry_ids)
		if not clean_entry_ids:
			return

		track_url=f"{self.business_service_url}/v1/business/{business_id}/knowledge-base/track-usage"

		try:
			from shared_layer.logging import LogContext as _LogCtx
			trace_id = _LogCtx.get_dict().get("trace_id")
			async with httpx.AsyncClient(timeout=self.kb_usage_timeout) as client:
				response=await client.post(
					track_url,
					json={"entry_ids": clean_entry_ids},
					headers=self._outbound_headers(trace_id=trace_id),
				)
				if response.status_code!=200:
					logger.warning(
						f"KB usage tracking failed with status {response.status_code}",
						business_id=business_id,
						kb_entry_count=len(clean_entry_ids),
					)
		except Exception as e:
			logger.warning(
				f"KB usage tracking failed ({type(e).__name__}): {e!r}",
				business_id=business_id,
				kb_entry_count=len(clean_entry_ids),
				error_type=type(e).__name__,
				error=repr(e),
			)

	@staticmethod
	def _clean_entry_ids(entry_ids: List[str]) -> List[str]:
		seen=set()
		clean=[]
		for entry_id in entry_ids or []:
			text=str(entry_id).strip()
			if text and text not in seen:
				seen.add(text)
				clean.append(text)
		return clean[:50]

	def _outbound_headers(self, *, trace_id: Optional[str] = None) -> Dict[str, str]:
		"""Build outbound headers for CE -> Business Service internal KB calls."""
		headers: Dict[str, str]={}
		if trace_id:
			from shared_layer.logging import TRACE_ID_HEADER
			headers[TRACE_ID_HEADER]=trace_id
		if self.internal_service_api_key:
			headers[_INTERNAL_SERVICE_KEY_HEADER]=self.internal_service_api_key
		return headers
