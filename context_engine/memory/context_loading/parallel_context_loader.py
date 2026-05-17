# context_engine/memory/context_loading/parallel_context_loader.py
"""
Parallel context loader for concurrent data fetching.

Loads cross-session summaries and adapter-provided context in parallel
with configurable timeouts for graceful degradation.
"""
import asyncio
from typing import Optional, Dict, Any

from context_engine.integrations.business_service.protocols import KnowledgeBaseContextClientProtocol
from context_engine.memory.context_loading.protocols import ParallelLoaderProtocol
from context_engine.memory.business_memory.business_memory_store import BusinessSummaryStore
from context_engine.memory.context_loading.models import ParallelLoadResult
from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("parallel-loader")


class ParallelContextLoader(ParallelLoaderProtocol):
	"""
	Loads context sources in parallel to reduce latency.

	Currently loads:
	- Cross-session business summaries when explicitly needed
	- User-selected Knowledge Base entries through the Business Service adapter
	- Auto-apply ambient KB entries when the context plan says KB may help

	The parallel execution framework supports adding more sources
	by adding protocol-backed adapters to load_all().
	"""

	def __init__(self, summary_store: BusinessSummaryStore,
					 knowledge_base_client: Optional[KnowledgeBaseContextClientProtocol] = None,
					 timeout: float = 2.0, cross_session_enabled: bool = True,
					 max_cross_session_summaries: int = 3, kb_enabled: bool = True):
		"""
		Initialize the parallel context loader.

		Args:
			summary_store: Store for business summaries
			knowledge_base_client: Adapter for Business Service-owned Knowledge Base entries
			timeout: Timeout in seconds for each load operation (default: 2.0)
			cross_session_enabled: Master switch for cross-session context loading
			max_cross_session_summaries: Maximum session summaries loaded when needed
			kb_enabled: Master switch for KB context loading
		"""
		self.summary_store=summary_store
		self.knowledge_base_client=knowledge_base_client
		self.timeout=timeout
		self.cross_session_enabled=cross_session_enabled
		self.max_cross_session_summaries=max(1, min(int(max_cross_session_summaries or 3), 10))
		self.kb_enabled=kb_enabled

	async def load_all(self, *, request: Any, context_needs: Any = None) -> ParallelLoadResult:
		"""
		Load all context sources in parallel.

		Operations that timeout or fail are logged but don't block
		the overall loading process (graceful degradation).

		Args:
			request: The incoming Request object

		Returns:
			ParallelLoadResult containing loaded data, timing info, and any errors
		"""
		business_id=request.business_id
		user_id=getattr(request, "user_id", None)
		session_id=getattr(request, "session_id", "none")
		data_type=getattr(request, "data_type", None)

		logger.info(f"Starting parallel context loading for business_id={business_id}, "
					f"session_id={session_id}")

		tasks: Dict[str, Any]={}

		if self._should_load_cross_session(context_needs):
			tasks["business_summaries"]=self._load_business_summaries(
				business_id=business_id,
				data_type=data_type,
				current_session_id=session_id,
				user_id=user_id,
			)
		else:
			logger.debug("Skipping cross-session summaries for request",
						 business_id=business_id, session_id=session_id,
						 context_needs=context_needs.model_dump() if hasattr(context_needs, "model_dump") else None)

		if self.knowledge_base_client and self.kb_enabled:
			filters=getattr(request, "filters", {}) or {}
			metadata=getattr(request, "metadata", {}) or {}
			kb_entry_ids=self._normalize_entry_ids(metadata.get("kb_entry_ids"))

			if kb_entry_ids:
				# User-selected KB wins. The user deliberately chose exact entries,
				# so selective artifacts like templates/checklists are allowed here.
				tasks["kb_entries"]=self.knowledge_base_client.load_kb_entries(
					business_id=business_id,
					domain=getattr(request, "domain", None),
					subdomain=filters.get("subdomain"),
					project_id=filters.get("project_id"),
					document_id=filters.get("document_id"),
					active_tools=getattr(request, "active_tools", []),
					entry_ids=kb_entry_ids,
				)
			elif getattr(context_needs, "candidate_kb_needed", False):
				# Detector-triggered KB is intentionally conservative: only ambient,
				# user-configured auto-apply policies/style/terminology are loaded.
				tasks["kb_entries"]=self.knowledge_base_client.load_auto_apply_ambient_entries(
					business_id=business_id, domain=getattr(request, "domain", None),
					subdomain=filters.get("subdomain"), project_id=filters.get("project_id"),
					document_id=filters.get("document_id"), active_tools=getattr(request, "active_tools", []), )

		results={}
		load_times={}
		errors=[]

		task_results=await asyncio.gather(*[self._execute_with_timeout(name, task) for name, task in tasks.items()],
										  return_exceptions=False, )

		for name, result, elapsed, error in task_results:
			results[name]=result
			load_times[name]=elapsed
			if error:
				errors.append(error)
			else:
				logger.info(f"Loaded {name} in {elapsed:.3f}s")

		return ParallelLoadResult(business_summary=results.get("business_summaries") or {},
								  kb_entries=results.get("kb_entries") or [], load_times=load_times, errors=errors, )

	def _should_load_cross_session(self, context_needs: Any) -> bool:
		"""Cross-session context is opt-in per request, not always-on."""
		if not self.cross_session_enabled:
			return False
		return bool(getattr(context_needs, "needs_cross_session", False))

	@staticmethod
	def _normalize_entry_ids(value: Any) -> list[str]:
		"""Normalize UI-provided KB ids without treating a string as iterable chars."""
		if not value:
			return []
		if isinstance(value, str):
			return [value] if value.strip() else []
		if isinstance(value, (list, tuple, set)):
			return [str(entry_id).strip() for entry_id in value if str(entry_id).strip()]
		return []

	async def _execute_with_timeout(self, name: str, coro):
		"""Execute a coroutine with timeout and timing."""
		loop=asyncio.get_running_loop()
		start_time=loop.time()
		task=asyncio.create_task(coro)

		try:
			result=await asyncio.wait_for(task, timeout=self.timeout)
			elapsed=loop.time() - start_time
			return name, result, elapsed, None

		except asyncio.TimeoutError:
			task.cancel()
			logger.warning(f"{name} timed out after {self.timeout}s")
			return name, None, self.timeout, f"{name} timed out after {self.timeout}s"

		except Exception as e:
			task.cancel()
			elapsed=loop.time() - start_time
			logger.error(f"{name} failed: {e}", exc_info=True)
			return name, None, elapsed, f"{name} failed: {str(e)}"

	async def _load_business_summaries(self, business_id: str, data_type: str,
									   current_session_id: str = None,
									   user_id: str = None) -> Optional[Dict[str, str]]:
		"""
		Load cross-session business memory from MongoDB.

		Fetches a small, bounded summary slice only when the request explicitly
		needs cross-session recall. The current session is excluded because its
		memory is already loaded from Redis/Mongo by ContextLoader.

		Args:
			business_id: Business identifier
			data_type: Type of data to load summaries for

		Returns:
			Dictionary with aggregated cross-session context, or None
		"""
		try:
			recent_sessions=await asyncio.to_thread(
				self.summary_store.get_recent_session_summaries,
				business_id,
				data_type,
				current_session_id=current_session_id,
				user_id=user_id,
				limit=self.max_cross_session_summaries,
			)

			if not recent_sessions:
				return None

			summaries=[]
			for session_doc in recent_sessions:
				summary_text=session_doc.get("session_summary", "")
				if summary_text:
					turn_count=session_doc.get("turn_count", 0)
					summaries.append(f"[{turn_count} turns] {summary_text}")

			if not summaries:
				return None

			return {"cross_session_context": "\n---\n".join(summaries), "session_count": len(recent_sessions), }
		except Exception as e:
			logger.error(f"Failed to load business summaries: {e}", exc_info=True)
			raise
