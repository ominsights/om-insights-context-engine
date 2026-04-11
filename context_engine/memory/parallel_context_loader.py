# context_engine/memory/parallel_context_loader.py
"""
Parallel context loader for concurrent data fetching.

Loads business summaries (and future context sources) in parallel
with configurable timeouts for graceful degradation.
"""
import asyncio
from typing import Optional, Dict, Any

from context_engine.core.interfaces import ParallelLoaderProtocol
from context_engine.memory.business_memory.business_memory_store import BusinessSummaryStore
from context_engine.memory.kb_context_loader import KBContextLoader
from context_engine.models.context_loading import ParallelLoadResult
from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("parallel-loader")


class ParallelContextLoader(ParallelLoaderProtocol):
	"""
	Loads context sources in parallel to reduce latency.

	Currently loads:
	- Business summaries (long-term AI-generated context from MongoDB)

	The parallel execution framework supports adding more sources
	(e.g., business profile, knowledge base) by adding tasks to load_all().
	"""
	
	def __init__(self, summary_store: BusinessSummaryStore, kb_loader: Optional[KBContextLoader] = None,
				 timeout: float = 2.0):
		"""
		Initialize the parallel context loader.

		Args:
			summary_store: Store for business summaries
			kb_loader: Loader for Knowledge Base entries
			timeout: Timeout in seconds for each load operation (default: 2.0)
		"""
		self.summary_store=summary_store
		self.kb_loader=kb_loader
		self.timeout=timeout
	
	async def load_all(self, *, request: Any) -> ParallelLoadResult:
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
		session_id=getattr(request, "session_id", "none")
		data_type=getattr(request, "data_type", None)
		
		logger.info(f"Starting parallel context loading for business_id={business_id}, "
					f"session_id={session_id}")
		
		tasks: Dict[str, Any]={"business_summaries": self._load_business_summaries(business_id, data_type), }
		
		if self.kb_loader:
			filters=getattr(request, "filters", {}) or {}
			metadata=getattr(request, "metadata", {}) or {}
			kb_entry_ids=metadata.get("kb_entry_ids")
			
			# Only load KB entries if user explicitly selected them in Ask AI
			# This is the guard: no selection = no KB injection = BAU flow
			if kb_entry_ids:
				tasks["kb_entries"]=self.kb_loader.load_kb_entries(business_id=business_id,
																   domain=getattr(request, "domain", None),
																   subdomain=filters.get("subdomain"),
																   project_id=filters.get("project_id"),
																   document_id=filters.get("document_id"),
																   active_tools=getattr(request, "active_tools", []),
																   entry_ids=kb_entry_ids, )
		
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
	
	async def _load_business_summaries(self, business_id: str, data_type: str) -> Optional[Dict[str, str]]:
		"""
		Load cross-session business memory from MongoDB.

		Fetches ALL session summaries for the business and aggregates them
		into a single context block. This gives the LLM awareness of what
		the user has worked on across previous sessions.

		Args:
			business_id: Business identifier
			data_type: Type of data to load summaries for

		Returns:
			Dictionary with aggregated cross-session context, or None
		"""
		try:
			all_sessions=await asyncio.to_thread(self.summary_store.get_all_session_summaries, business_id, data_type)
			
			if not all_sessions:
				return None
			
			# Aggregate session summaries into a concise cross-session context block.
			# Sort by last_updated (most recent first) and cap to avoid token bloat.
			# Sort by last_updated (most recent first). Normalize to string for safe
			# comparison — MongoDB returns datetime objects, but we guard against
			# any type inconsistency by converting to ISO string.
			def _sort_key(s):
				ts = s.get("last_updated")
				if ts is None:
					return ""
				if hasattr(ts, "isoformat"):
					return ts.isoformat()
				return str(ts)

			sorted_sessions = sorted(all_sessions, key=_sort_key, reverse=True)
			
			# Keep the 5 most recent session summaries to stay within token budget
			max_sessions=5
			summaries=[]
			for session_doc in sorted_sessions[:max_sessions]:
				summary_text=session_doc.get("session_summary", "")
				if summary_text:
					turn_count=session_doc.get("turn_count", 0)
					summaries.append(f"[{turn_count} turns] {summary_text}")
			
			if not summaries:
				return None
			
			return {"cross_session_context": "\n---\n".join(summaries), "session_count": len(all_sessions), }
		except Exception as e:
			logger.error(f"Failed to load business summaries: {e}", exc_info=True)
			raise