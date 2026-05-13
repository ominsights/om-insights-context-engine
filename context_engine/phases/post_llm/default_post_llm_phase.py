# context_engine/phases/post_llm/default_post_llm_phase.py
"""
Default Post-LLM Phase Implementation.

Handles asynchronous persistence of session memory and business summaries.
Runs in background after response is returned to user.
"""

import asyncio
from typing import Any, Dict, List, Literal, Optional, Set

from context_engine.core.interfaces import PersistenceCoordinatorProtocol, PostTurnHookProtocol, TurnSignalTrackerProtocol
from context_engine.core.phases import PostLLMPhaseProtocol
from context_engine.models.phase_results import PreLLMResult, LLMResult
from context_engine.models.request import Request
from context_engine.phases.post_llm.hooks import (
	build_post_turn_hook_payload,
	grounding_guard_result_for_hooks,
	serialize_tool_results_for_hooks,
	track_post_turn_hooks,
)
from context_engine.phases.post_llm.turn_signals import (
	build_token_usage,
	build_turn_signal_payload,
	kb_entry_ids_from_context,
	normalized_token_usage,
	normalized_values,
)
from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("context-engine")


class DefaultPostLLMPhase(PostLLMPhaseProtocol):
	"""Default implementation of post-LLM phase."""

	def __init__(self, persistence_coordinator: PersistenceCoordinatorProtocol, timeout_seconds: int = 30,
				 turn_signal_tracker: TurnSignalTrackerProtocol = None, max_inflight_tasks: int = 24,
				 turn_signal_timeout_seconds: float = 5.0, dispatch_mode: str = "inprocess",
				 post_turn_hooks: Optional[List[PostTurnHookProtocol]] = None,
				 post_turn_hook_timeout_seconds: float = 5.0):
		self.persistence_coordinator=persistence_coordinator
		self.timeout_seconds=timeout_seconds
		self.turn_signal_tracker=turn_signal_tracker
		self.max_inflight_tasks=max(1, max_inflight_tasks)
		self.turn_signal_timeout_seconds=turn_signal_timeout_seconds
		self.dispatch_mode=(dispatch_mode or "inprocess").strip().lower()
		self.post_turn_hooks=list(post_turn_hooks or [])
		self.post_turn_hook_timeout_seconds=max(0.1, float(post_turn_hook_timeout_seconds or 5.0))
		self._inflight_tasks: Set[asyncio.Task]=set()
	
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

		has_hooks=bool(self.post_turn_hooks)
		if not request.session_id and not has_hooks:
			logger.info(
				"Skipping session-bound post-LLM persistence because request has no session_id",
				event="persistence_skipped_no_session",
				request_id=request.request_id,
				business_id=request.business_id,
				user_id=request.user_id,
			)
			tracker.end_stage("persistence_scheduled", metadata={"async": False, "skipped": "no_session_id"})
			return
		
		mode: Literal["full", "essential", "hooks_only"]="full" if request.session_id else "hooks_only"
		if request.session_id and len(self._inflight_tasks) >= self.max_inflight_tasks:
			mode="essential"
			logger.warning(
				f"Post-LLM backpressure triggered for session {request.session_id}; scheduling essential-only persistence",
				business_id=request.business_id,
				session_id=request.session_id,
				request_id=request.request_id,
				event="persistence_backpressure",
				inflight_task_count=len(self._inflight_tasks),
				max_inflight_tasks=self.max_inflight_tasks,
			)
		
		if self.dispatch_mode!="inprocess":
			logger.warning(
				f"Unsupported post-LLM dispatch mode '{self.dispatch_mode}', falling back to in-process dispatch",
				event="persistence_dispatch_fallback",
				request_id=request.request_id,
				business_id=request.business_id,
				session_id=request.session_id,
			)

		hook_payload=self._build_post_turn_hook_payload(
			request=request,
			llm_result=llm_result,
			pre_llm_result=pre_llm_result,
			tracker=tracker,
		) if has_hooks else None
		
		# Dispatch boundary is intentionally isolated here so a future queue-backed
		# implementation (for example SQS + DLQ) can replace only this section.
		task=asyncio.create_task(
			self._persist_turn_background(
				request=request,
				llm_result=llm_result,
				pre_llm_result=pre_llm_result,
				tracker=tracker,
				mode=mode,
				hook_payload=hook_payload,
			),
			name=f"post-llm:{request.request_id}",
		)
		self._inflight_tasks.add(task)
		task.add_done_callback(self._inflight_tasks.discard)
		
		tracker.end_stage("persistence_scheduled", metadata={"async": True, "mode": mode, "dispatch_mode": self.dispatch_mode})
		
	async def _persist_turn_background(self, request: Request, llm_result: LLMResult,
									   pre_llm_result: PreLLMResult, tracker: Any,
									   mode: Literal["full", "essential", "hooks_only"]="full",
									   hook_payload: Optional[Dict[str, Any]] = None) -> None:
		"""
		Background task for persisting turn data.
		
		Runs after HTTP response is returned to user.
		Logs errors but doesn't raise (user already got response).
		Has a bounded timeout for request-owned bookkeeping. Blocking persistence
		work itself runs on the dedicated persistence executor.
		"""
		try:
			persistence_result={}
			final_status="skipped"
			signals_tracked=False
			signal_error=None
			if request.session_id and mode!="hooks_only":
				persistence_result=await asyncio.wait_for(
					self.persistence_coordinator.persist_turn_async(business_id=request.business_id,
																	session_id=request.session_id, user_id=request.user_id,
																	user_query=request.query,
																	ai_response=llm_result.response_text,
																	langchain_memory=pre_llm_result.langchain_memory,
																	mcp_context=pre_llm_result.mcp_context,
																	session_context=pre_llm_result.session_context,
																	mode=mode),
					timeout=self.timeout_seconds)
				final_status=self._compute_persistence_status(mode=mode, persistence_result=persistence_result)
				signals_tracked, signal_error = await self._track_turn_signals(
					request=request,
					llm_result=llm_result,
					pre_llm_result=pre_llm_result,
					tracker=tracker,
					persistence_result=persistence_result,
					persistence_status=final_status,
					mode=mode,
				)

			hook_summary=await self._track_post_turn_hooks(
				request=request,
				tracker=tracker,
				hook_payload=hook_payload,
				persistence_result=persistence_result,
				persistence_status=final_status,
				mode=mode,
			)
			
			self._emit_persistence_outcome(
				request=request,
				mode=mode,
				persistence_result=persistence_result,
				status=final_status,
				turn_signals_tracked=signals_tracked,
				turn_signal_error=signal_error,
				hook_summary=hook_summary,
			)
		
		except asyncio.TimeoutError:
			logger.warning(f"Background persistence timed out for session {request.session_id}",
						   extra={"business_id": request.business_id, "session_id": request.session_id,
								  "timeout_seconds": self.timeout_seconds})
			signals_tracked, signal_error = await self._track_turn_signals(
				request=request,
				llm_result=llm_result,
				pre_llm_result=pre_llm_result,
				tracker=tracker,
				persistence_result={},
				persistence_status="failed",
				mode=mode,
			) if request.session_id else (False, None)
			hook_summary=await self._track_post_turn_hooks(
				request=request,
				tracker=tracker,
				hook_payload=hook_payload,
				persistence_result={},
				persistence_status="failed",
				mode=mode,
			)
			self._emit_persistence_outcome(
				request=request,
				mode=mode,
				status="failed",
				error="background_timeout",
				session_persisted=False,
				mongo_written=False,
				turn_signals_tracked=signals_tracked,
				turn_signal_error=signal_error,
				hook_summary=hook_summary,
			)
		except Exception as e:
			# Log but don't raise - user already got their response
			logger.error(f"Background persistence failed for session {request.session_id}: {str(e)}",
						 extra={"business_id": request.business_id, "session_id": request.session_id,
								"error_type": type(e).__name__}, exc_info=True)
			signals_tracked, signal_error = await self._track_turn_signals(
				request=request,
				llm_result=llm_result,
				pre_llm_result=pre_llm_result,
				tracker=tracker,
				persistence_result={},
				persistence_status="failed",
				mode=mode,
			) if request.session_id else (False, None)
			hook_summary=await self._track_post_turn_hooks(
				request=request,
				tracker=tracker,
				hook_payload=hook_payload,
				persistence_result={},
				persistence_status="failed",
				mode=mode,
			)
			self._emit_persistence_outcome(
				request=request,
				mode=mode,
				status="failed",
				error=f"{type(e).__name__}: {e}",
				session_persisted=False,
				mongo_written=False,
				turn_signals_tracked=signals_tracked,
				turn_signal_error=signal_error,
				hook_summary=hook_summary,
			)

	def _emit_persistence_outcome(self, *, request: Request, mode: str, persistence_result: dict | None = None,
								  turn_signals_tracked: bool = False, turn_signal_error: str | None = None,
								  status: str | None = None, error: str | None = None,
								  session_persisted: bool | None = None,
								  mongo_written: bool | None = None,
								  hook_summary: Optional[Dict[str, Any]] = None) -> None:
		result=persistence_result or {}
		result_errors=list(result.get("errors", []))
		if turn_signal_error:
			result_errors.append("turn_signal_tracking_failed")
		final_status=status or self._compute_persistence_status(mode=mode, persistence_result=result)
		logger.info(
			"Persistence outcome recorded",
			event="persistence_outcome",
			request_id=request.request_id,
			business_id=request.business_id,
			session_id=request.session_id,
			user_id=request.user_id,
			status=final_status,
			persistence_mode=mode,
			dispatch_mode=self.dispatch_mode,
			session_persisted=result.get("session_persisted", session_persisted),
			compression_applied=result.get("compression_applied", False),
			rollup_applied=result.get("rollup_applied", False),
			summary_updated=result.get("summary_updated", False),
			degraded_mode=result.get("degraded_mode", mode=="essential"),
			mongo_written=result.get("summary_persisted", mongo_written),
			turn_signals_tracked=turn_signals_tracked,
			post_turn_hooks_succeeded=(hook_summary or {}).get("succeeded"),
			post_turn_hooks_failed=(hook_summary or {}).get("failed"),
			error=error,
			errors=result_errors or None,
			skipped_steps=result.get("skipped_steps") or None,
			**(result.get("timings", {}) or {}),
		)

	@staticmethod
	def _compute_persistence_status(*, mode: str, persistence_result: Optional[dict]) -> str:
		result=persistence_result or {}
		if mode=="essential":
			return "partial"
		if result.get("errors") or result.get("skipped_steps"):
			return "partial"
		return "success"

	async def _track_turn_signals(self, *, request: Request, llm_result: LLMResult,
								  pre_llm_result: PreLLMResult, tracker: Any,
								  persistence_result: Optional[dict],
								  persistence_status: str,
								  mode: str) -> tuple[bool, Optional[str]]:
		if not self.turn_signal_tracker:
			return False, None

		payload=self._build_turn_signal_payload(
			request=request,
			llm_result=llm_result,
			pre_llm_result=pre_llm_result,
			tracker=tracker,
			persistence_result=persistence_result or {},
			persistence_status=persistence_status,
			mode=mode,
		)
		if not payload:
			return False, None

		try:
			await asyncio.wait_for(
				self.turn_signal_tracker.track_turn_signals(
					business_id=request.business_id,
					payload=payload,
				),
				timeout=self.turn_signal_timeout_seconds,
			)
			return True, None
		except Exception as e:
			logger.warning(
				f"Background turn-signal tracking failed for session {request.session_id}: {e}",
				extra={"business_id": request.business_id, "session_id": request.session_id},
			)
			return False, str(e)

	def _build_turn_signal_payload(self, *, request: Request, llm_result: LLMResult,
								   pre_llm_result: PreLLMResult, tracker: Any,
								   persistence_result: dict, persistence_status: str,
								   mode: str) -> Dict[str, Any]:
		return build_turn_signal_payload(
			request=request,
			llm_result=llm_result,
			pre_llm_result=pre_llm_result,
			tracker=tracker,
			persistence_result=persistence_result,
			persistence_status=persistence_status,
			mode=mode,
		)

	def _build_post_turn_hook_payload(self, *, request: Request, llm_result: LLMResult,
									  pre_llm_result: PreLLMResult, tracker: Any) -> Dict[str, Any]:
		return build_post_turn_hook_payload(
			request=request,
			llm_result=llm_result,
			pre_llm_result=pre_llm_result,
			tracker=tracker,
		)

	@staticmethod
	def _serialize_tool_results_for_hooks(pre_llm_result: PreLLMResult) -> list[Dict[str, Any]]:
		return serialize_tool_results_for_hooks(pre_llm_result)

	@staticmethod
	def _grounding_guard_result_for_hooks(pre_llm_result: PreLLMResult) -> Optional[Dict[str, Any]]:
		return grounding_guard_result_for_hooks(pre_llm_result)

	async def _track_post_turn_hooks(self, *, request: Request, tracker: Any,
									 hook_payload: Optional[Dict[str, Any]],
									 persistence_result: Dict[str, Any],
									 persistence_status: str, mode: str) -> Dict[str, Any]:
		return await track_post_turn_hooks(
			hooks=self.post_turn_hooks,
			hook_timeout_seconds=self.post_turn_hook_timeout_seconds,
			request=request,
			tracker=tracker,
			hook_payload=hook_payload,
			persistence_result=persistence_result,
			persistence_status=persistence_status,
			mode=mode,
		)

	@staticmethod
	def _build_token_usage(*, combined_usage: Optional[Dict[str, int]],
						   kb_stage_metadata: Dict[str, Any]) -> Dict[str, Dict[str, int]]:
		return build_token_usage(combined_usage=combined_usage, kb_stage_metadata=kb_stage_metadata)

	@staticmethod
	def _normalized_token_usage(token_usage: Optional[Dict[str, Any]]) -> Dict[str, int]:
		return normalized_token_usage(token_usage)

	@staticmethod
	def _normalized_values(value: Any) -> List[str]:
		return normalized_values(value)

	@staticmethod
	def _kb_entry_ids(kb_context: Any) -> List[str]:
		return kb_entry_ids_from_context(kb_context)
