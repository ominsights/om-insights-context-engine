# context_engine/phases/post_llm/default_post_llm_phase.py
"""
Default Post-LLM Phase Implementation.

Handles asynchronous persistence of session memory and business summaries.
Runs in background after response is returned to user.
"""

import asyncio
from typing import Any

from context_engine.core.interfaces import PersistenceCoordinatorProtocol
from context_engine.core.phases import PostLLMPhaseProtocol
from context_engine.memory.kb_context_loader import KBContextLoader
from context_engine.models.phase_results import PreLLMResult, LLMResult
from context_engine.models.request import Request
from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("context-engine")


class DefaultPostLLMPhase(PostLLMPhaseProtocol):
	"""
	Default implementation of post-LLM phase.
	...
	"""
	
	def __init__(self, persistence_coordinator: PersistenceCoordinatorProtocol, timeout_seconds: int = 30,
				 kb_context_loader: KBContextLoader = None):
		"""
		Initialize post-LLM phase.
		
		Args:
			persistence_coordinator: Coordinator for data persistence
			timeout_seconds: Timeout for persistence operations (default: 30s)
			kb_context_loader: Optional loader to track usage
		"""
		self.persistence_coordinator=persistence_coordinator
		self.timeout_seconds=timeout_seconds
		self.kb_context_loader=kb_context_loader
	
	async def execute(self, request: Request, llm_result: LLMResult, pre_llm_result: PreLLMResult,
					  tracker: Any) -> None:
		"""
		Execute post-LLM phase.
		
		Schedules persistence as background task (fire-and-forget).
		
		Args:
			request: The original Request object
			llm_result: Result from LLM phase
			pre_llm_result: Result from pre-LLM phase
			tracker: Telemetry tracker for observability
		"""
		tracker.start_stage("persistence_scheduled")
		
		# Fire and forget - persistence happens out-of-band after response is returned.
		# Safe in ECS Fargate (Context Engine runtime) since the event loop is persistent.
		asyncio.create_task(
			self._persist_turn_background(request=request, llm_result=llm_result, pre_llm_result=pre_llm_result))
		
		tracker.end_stage("persistence_scheduled", metadata={"async": True})
	
	async def _persist_turn_background(self, request: Request, llm_result: LLMResult,
									   pre_llm_result: PreLLMResult) -> None:
		"""
		Background task for persisting turn data.
		
		Runs after HTTP response is returned to user.
		Logs errors but doesn't raise (user already got response).
		Has timeout to prevent zombie tasks.
		"""
		try:
			persistence_result=await asyncio.wait_for(
				self.persistence_coordinator.persist_turn_async(business_id=request.business_id,
																session_id=request.session_id, user_id=request.user_id,
																user_query=request.query,
																ai_response=llm_result.response_text,
																langchain_memory=pre_llm_result.langchain_memory,
																mcp_context=pre_llm_result.mcp_context,
																session_context=pre_llm_result.session_context),
				timeout=self.timeout_seconds)
			
			logger.info(f"Background persistence completed for session {request.session_id}",
						extra={"business_id": request.business_id, "session_id": request.session_id,
							   "timings": persistence_result.get("timings", {}),
							   "compression_applied": persistence_result.get("compression_applied", False),
							   "rollup_applied": persistence_result.get("rollup_applied", False)})
			# Track KB entry usage if configured and entries exist
			kb_context=getattr(pre_llm_result.mcp_context, "kb_context", None)
			if self.kb_context_loader and kb_context and kb_context.trace:
				kb_entry_ids=[t.entry_id for t in kb_context.trace if t.entry_id]
				if kb_entry_ids:
					try:
						await asyncio.wait_for(self.kb_context_loader.track_kb_usage(business_id=request.business_id,
																					 entry_ids=kb_entry_ids),
											   timeout=5.0)
					except Exception as e:
						logger.warning(f"Background KB tracking failed for session {request.session_id}: {str(e)}",
									   extra={"business_id": request.business_id})
		
		except asyncio.TimeoutError:
			logger.warning(f"Background persistence timed out for session {request.session_id}",
						   extra={"business_id": request.business_id, "session_id": request.session_id,
								  "timeout_seconds": self.timeout_seconds})
		except Exception as e:
			# Log but don't raise - user already got their response
			logger.error(f"Background persistence failed for session {request.session_id}: {str(e)}",
						 extra={"business_id": request.business_id, "session_id": request.session_id,
								"error_type": type(e).__name__}, exc_info=True)