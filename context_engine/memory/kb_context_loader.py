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

from context_engine.core.interfaces import KBUsageTrackerProtocol
from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("context-engine.kb-loader")

# Default Business Service base URL (overridden via config)
_DEFAULT_BUSINESS_SERVICE_URL="http://localhost:8005"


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
	
	def __init__(self, business_service_url: str = _DEFAULT_BUSINESS_SERVICE_URL, timeout: float = 2.0,
				 default_token_budget: int = 2000, ):
		"""
		Initialize the KB context loader.

		Args:
			business_service_url: Base URL of the Business Service API
			timeout: HTTP request timeout in seconds
			default_token_budget: Default max tokens for KB context
		"""
		self.business_service_url=business_service_url.rstrip("/")
		self.timeout=timeout
		self.default_token_budget=default_token_budget
	
	async def load_kb_entries(self, business_id: str, domain: Optional[str] = None, subdomain: Optional[str] = None,
							  project_id: Optional[str] = None, document_id: Optional[str] = None,
							  active_tools: Optional[List[str]] = None, token_budget: Optional[int] = None,
							  entry_ids: Optional[List[str]] = None, ) -> List[Dict[str, Any]]:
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

		Returns:
			List of resolved KB entry dicts with content loaded, within token budget.
			Returns empty list on error (graceful degradation).
		"""
		resolve_url=(f"{self.business_service_url}/v1/business/{business_id}"
					 f"/knowledge-base/resolve")
		
		payload={"domain": domain, "subdomain": subdomain, "project_id": project_id, "document_id": document_id,
				 "active_tools": active_tools or [], "token_budget": token_budget or self.default_token_budget,
				 "entry_ids": entry_ids or [], }
		
		max_retries=3
		retry_delay=0.5

		# Propagate trace_id for cross-service log correlation
		from shared_layer.logging.context import LogContext as _LogCtx
		from shared_layer.logging.middleware import TRACE_ID_HEADER
		trace_id = _LogCtx.get_dict().get("trace_id")
		outbound_headers = {TRACE_ID_HEADER: trace_id} if trace_id else {}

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
	
	async def track_kb_usage(self, business_id: str, entry_ids: List[str]) -> None:
		"""
		Track usage of KB entries.
		
		Args:
			business_id: Business identifier
			entry_ids: List of KB entry IDs used
		"""
		if not entry_ids:
			return
		
		track_url=(f"{self.business_service_url}/v1/business/{business_id}"
				   f"/knowledge-base/track-usage")
		
		payload={"entry_ids": entry_ids}
		
		try:
			from shared_layer.logging.context import LogContext as _LogCtx
			from shared_layer.logging.middleware import TRACE_ID_HEADER
			trace_id = _LogCtx.get_dict().get("trace_id")
			headers = {TRACE_ID_HEADER: trace_id} if trace_id else {}
			async with httpx.AsyncClient(timeout=self.timeout) as client:
				response=await client.post(track_url, json=payload, headers=headers)
				if response.status_code!=200:
					logger.warning(f"KB track usage failed with status {response.status_code}", business_id=business_id)
		except Exception as e:
			logger.warning(f"KB track usage failed: {e}", business_id=business_id, error=str(e))
