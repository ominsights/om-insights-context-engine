# context_engine/service/context_engine_service.py
"""
Context Engine Service - Lean orchestration layer.

This service coordinates the three-phase pipeline:
1. PRE-LLM: Load context, assemble MCP context, execute tools, build prompt
2. LLM CALL: Invoke the language model
3. POST-LLM: Persist session memory and business summaries

All phases are injectable via protocols, enabling easy extension and testing.
"""

from typing import Dict, Any, Optional, Sequence

from context_engine.exceptions.base import ContextEngineException
from context_engine.grounding.protocols import (
	AnswerGroundingGuardProtocol,
	GroundingEvidenceExtractorProtocol,
	GroundingModeDeriverProtocol,
)
from context_engine.memory.session_memory.protocols import SessionMemoryStoreProtocol
from context_engine.models.context_strategy import ContextStrategyTrace
from context_engine.grounding.models import GroundingEvaluationInput, GroundingGuardResult
from context_engine.models.phase_results import PreLLMResult
from context_engine.models.mcp_response import (
	CEResponseData,
	InternalResponseBundle,
	TokenUsageSummary,
	build_structured_data,
	extract_source_refs,
	extract_tools_used,
)
from context_engine.models.request import Request
from context_engine.observability.protocols import TelemetryProtocol
from context_engine.phases.protocols import (
	KBRefinementPhaseProtocol,
	LLMPhaseProtocol,
	PostLLMPhaseProtocol,
	PreLLMPhaseProtocol,
)
from context_engine.scope import has_trusted_document_scope
from context_engine.service.semantic_cache_handler import SemanticCacheHitMixin
from context_engine.structured_extraction.response_builder import (
	build_structured_passthrough_response,
	is_raw_structured_extraction,
)
from shared_layer.logging import log_operation, StructuredLogger

logger=StructuredLogger.get_logger("context-engine")


class ContextEngineService(SemanticCacheHitMixin):
	"""
	Lean orchestration service for the Context Engine.
	
	Single Responsibility: Coordinate the pipeline flow.
	Open/Closed: Add new phase implementations without modifying this class.
	Dependency Inversion: Depends on protocols, not concrete implementations.
	
	Request Flow:
	┌─────────────────────────────────────────────────────────────┐
	│  PRE-LLM PHASE (PreLLMPhaseProtocol)                        │
	│  ├─ 1. Load Context (parallel)                              │
	│  │     ├─ Session memory from Redis                         │
	│  │     └─ Business resources from MongoDB                   │
	│  ├─ 2. Assemble MCP Context                                 │
	│  ├─ 3. Execute MCP Tools                                    │
	│  └─ 4. Build Prompt                                         │
	├─────────────────────────────────────────────────────────────┤
	│  LLM PHASE (LLMPhaseProtocol)                               │
	│  └─ 5. Invoke LLM                                           │
	├─────────────────────────────────────────────────────────────┤
	│  POST-LLM PHASE (PostLLMPhaseProtocol)                      │
	│  └─ 6. Persist Turn (async, non-blocking)                   │
	│        ├─ Session memory → Redis                            │
	│        ├─ Rolling summary → Session metadata                │
	│        └─ Business summary → MongoDB (every N turns)        │
	└─────────────────────────────────────────────────────────────┘
	
	To extend phases (decorator pattern):
		# Wrap any phase with additional behavior
		cached_pre_llm = CachedPreLLMPhase(default_pre_llm, cache)
		service = ContextEngineService(
			pre_llm_phase=cached_pre_llm,
			llm_phase=default_llm,
			post_llm_phase=analytics_post_llm
		)
	"""
	
	def __init__(self, pre_llm_phase: PreLLMPhaseProtocol, llm_phase: LLMPhaseProtocol,
				 post_llm_phase: PostLLMPhaseProtocol, telemetry: TelemetryProtocol,
				 kb_refinement_phase: KBRefinementPhaseProtocol = None,
				 session_memory_store: SessionMemoryStoreProtocol = None,
				 summarization_language_model: Any = None,
				 grounding_guard: Optional[AnswerGroundingGuardProtocol] = None,
				 grounding_mode_deriver: Optional[GroundingModeDeriverProtocol] = None,
				 grounding_evidence_extractor: Optional[GroundingEvidenceExtractorProtocol] = None, ):
		"""
		Initialize the Context Engine Service.
		
		Args:
			pre_llm_phase: Phase for context loading, assembly, tools, prompt
			llm_phase: Phase for LLM invocation
			post_llm_phase: Phase for persistence (async)
			telemetry: Telemetry coordinator for logging and metrics
			kb_refinement_phase: Optional KB refinement phase (two-pass architecture)
			session_memory_store: Store used only by session-cache post-LLM bookkeeping
			summarization_language_model: LLM used by cache-hit memory objects
			grounding_guard: Optional answer grounding evaluator (Step 11.5)
			grounding_mode_deriver: Optional grounding-mode derivation collaborator
			grounding_evidence_extractor: Optional evidence snapshot collaborator
		"""
		self.pre_llm_phase=pre_llm_phase
		self.llm_phase=llm_phase
		self.post_llm_phase=post_llm_phase
		self.telemetry=telemetry
		self.kb_refinement_phase=kb_refinement_phase
		self.session_memory_store=session_memory_store
		self.summarization_language_model=summarization_language_model
		self.grounding_guard=grounding_guard
		self.grounding_mode_deriver=grounding_mode_deriver
		self.grounding_evidence_extractor=grounding_evidence_extractor
	
	@log_operation(component="ContextEngineService")
	async def process_request(self, request: Request, trace_id: str = None) -> InternalResponseBundle:
		"""
		Process an incoming request through the Context Engine pipeline.
		
		Args:
			request: The incoming request containing query and metadata
			trace_id: Optional trace ID for request tracking
			
		Returns:
			Dictionary containing:
				- response: LLM-generated response text
				- response_mode: Format mode (auto, summary, tabular, etc.)
				- debug_logs: Debug information (if request.debug=True)
				
		Raises:
			ContextEngineException: If any phase fails critically
		"""
		with self.telemetry.track_request(request, trace_id=trace_id) as tracker:
			try:
				session_payload = (getattr(request, "metadata", None) or {}).get("session_cache_payload")
				
				if session_payload:
					return await self._handle_semantic_cache_hit(
						request=request,
						session_payload=session_payload,
						tracker=tracker,
					)
				
				pre_llm_result=await self.pre_llm_phase.execute(request, tracker)
				if is_raw_structured_extraction(request):
					tool_messages=self._internal_tool_messages(pre_llm_result)
					public=build_structured_passthrough_response(
						request=request,
						tracker=tracker,
						pre_llm_result=pre_llm_result,
						tool_messages=tool_messages,
					)
					tracker.complete(response=public.response, status="success",
									 metadata={"response_mode": public.response_mode, "structured_passthrough": True})
					return InternalResponseBundle(
						public=public,
						tool_messages=tool_messages,
						grounding_guard_result=None,
					)
				llm_result=await self.llm_phase.execute(pre_llm_result.final_messages, pre_llm_result.mcp_context,
														tracker)
				pass1_response_text=llm_result.response_text
				
				kb_context=getattr(pre_llm_result.mcp_context, "kb_context", None)
				response_mode=getattr(pre_llm_result.mcp_context, "response_mode", None) or "auto"
				evidence_messages=self._internal_tool_messages(pre_llm_result)
				context_strategy = getattr(pre_llm_result.mcp_context, "context_strategy", None)
				
				kb_refinement_triggered = (
					self.kb_refinement_phase
					and kb_context
					and self.kb_refinement_phase.should_refine(
						kb_context,
						llm_result.response_text,
						response_mode=response_mode,
					)
				)
				
				if kb_refinement_triggered:
					original_response = pass1_response_text
					llm_result=await self.kb_refinement_phase.execute(
						original_response=original_response,
						kb_context=kb_context,
						tracker=tracker,
						response_mode=response_mode,
						evidence_messages=evidence_messages,
						prior_token_usage=llm_result.token_usage,
					)
					tracker.record_metric("token_usage", llm_result.token_usage)
					
					if context_strategy and hasattr(context_strategy, "mark_actual"):
						refinement_accepted = llm_result.response_text != original_response
						kb_stage_meta = {}
						for stage in getattr(tracker, "_stages", []):
							if stage.get("name") == "kb_refinement":
								kb_stage_meta = stage.get("metadata", {})
								break
						
						context_strategy.mark_actual(
							kb_refinement_triggered=True,
							kb_refinement_accepted=refinement_accepted,
							kb_refinement_rejection_reason=kb_stage_meta.get("error"),
							kb_refinement_confidence=kb_stage_meta.get("validation", {}).get("confidence"),
							kb_refinement_template_coverage_pct=kb_stage_meta.get("template_coverage_pct"),
							kb_refinement_missing_fields=kb_stage_meta.get("missing_template_fields", []),
							kb_refinement_pass2_tokens=kb_stage_meta.get("pass2_token_usage", {}).get("total", 0),
						)

				grounding_result=await self._run_grounding_guard(
					request=request,
					llm_result=llm_result,
					context_strategy=context_strategy,
					mcp_context=pre_llm_result.mcp_context,
					tool_messages=evidence_messages,
					tool_stage_summary=getattr(pre_llm_result.mcp_context, "_tool_stage_summary", {}) or {},
					response_mode=response_mode,
					pass1_response_text=pass1_response_text if kb_refinement_triggered else None,
					tracker=tracker,
					cache_tier=None,
				)
				
				await self.post_llm_phase.execute(request, llm_result, pre_llm_result, tracker)
				tracker.complete(response=llm_result.response_text, status="success",
								 metadata={"response_mode": response_mode})
				
				tool_messages=self._internal_tool_messages(pre_llm_result)
				public=self._build_public_response(
					request=request,
					tracker=tracker,
					response_text=llm_result.response_text,
					response_mode=response_mode,
					context_strategy=self._strategy_to_dict(
						getattr(pre_llm_result.mcp_context, "context_strategy", None)
					),
					debug_logs=pre_llm_result.debug_logs if request.debug else [],
					tool_results=tool_messages,
					combined_token_usage=llm_result.token_usage,
					preferred_tools=(getattr(pre_llm_result.mcp_context, "_tool_stage_summary", {}) or {}).get(
						"selected_tools", []
					),
				)
				return InternalResponseBundle(
					public=public,
					tool_messages=tool_messages,
					grounding_guard_result=self._grounding_result_to_dict(grounding_result),
				)
			
			except ContextEngineException:
				tracker.complete(status="error")
				raise
			except Exception as e:
				tracker.log_error(e, stage="request_processing")
				tracker.complete(status="error")
				raise ContextEngineException(message=f"Request processing failed: {str(e)}", stage="request_processing",
											 component="ContextEngineService", cause=e)

	@staticmethod
	def _extract_tool_messages(messages) -> list:
		"""Extract ToolMessage objects from the final message sequence for cache storage."""
		from langchain_core.messages import ToolMessage
		if not messages:
			return []
		return [m for m in messages if isinstance(m, ToolMessage)]

	@staticmethod
	def _internal_tool_messages(pre_llm_result: PreLLMResult) -> list:
		"""Return full internal tool messages, falling back to prompt messages for legacy tests."""
		context=getattr(pre_llm_result, "mcp_context", None)
		internal=list(getattr(context, "tool_results", None) or [])
		if internal:
			return internal
		return ContextEngineService._extract_tool_messages(getattr(pre_llm_result, "final_messages", None))

	async def _run_grounding_guard(self, *, request: Request, llm_result: Any, context_strategy: Any,
								   mcp_context: Any, tool_messages: Sequence[Any],
								   tool_stage_summary: Dict[str, Any], response_mode: str,
								   pass1_response_text: Optional[str], tracker: Any,
								   cache_tier: Optional[str]) -> Optional[GroundingGuardResult]:
		"""Run Step 11.5 grounding guard without changing response text."""
		if not (self.grounding_guard and self.grounding_mode_deriver and self.grounding_evidence_extractor):
			return None

		trace_id=getattr(getattr(tracker, "context", None), "trace_id", None)
		tracker.start_stage("grounding_guard")
		try:
			grounding_mode=self.grounding_mode_deriver.derive(
				request,
				context_strategy=context_strategy,
				mcp_context=mcp_context,
			)
			evidence=self.grounding_evidence_extractor.extract(
				tool_messages=tool_messages,
				tool_stage_summary=tool_stage_summary,
				request_filters=getattr(request, "filters", None) or {},
			)
			evaluation_input=GroundingEvaluationInput(
				request_id=getattr(request, "request_id", None),
				trace_id=trace_id,
				business_id=request.business_id,
				session_id=request.session_id,
				conversation_id=request.conversation_id,
				user_id=request.user_id,
				query=request.query,
				filters=dict(request.filters or {}),
				active_tools=list(request.active_tools or []),
				response_mode=response_mode,
				grounding_mode=grounding_mode,
				final_response_text=llm_result.response_text,
				pass1_response_text=pass1_response_text,
				context_strategy=self._strategy_to_dict(context_strategy),
				evidence=evidence,
				cache_tier=cache_tier,
			)
			result=await self.grounding_guard.evaluate(evaluation_input)
			self._mark_grounding_result(context_strategy=context_strategy, result=result)
			self._attach_grounding_result(mcp_context=mcp_context, result=result)
			tracker.end_stage("grounding_guard", metadata={
				"grounding_mode": result.grounding_mode.value,
				"grounding_passed": result.grounding_passed,
				"grounding_action": result.grounding_action.value,
				"grounding_reason": result.grounding_reason,
				"tool_result_count": evidence.tool_result_count,
				"usable_evidence_count": evidence.usable_evidence_count,
				"guard_schema_version": result.guard_schema_version,
			})
			return result
		except Exception as e:
			logger.warning(
				f"Answer grounding guard failed open: {e}",
				event="grounding_guard_failed_open",
				request_id=getattr(request, "request_id", None),
				business_id=request.business_id,
				session_id=request.session_id,
				error_type=type(e).__name__,
			)
			if hasattr(tracker, "add_warning"):
				tracker.add_warning(
					"GROUNDING_GUARD_ERROR",
					f"Grounding guard failed open: {type(e).__name__}",
					"grounding_guard",
					"warning",
				)
			tracker.end_stage("grounding_guard", status="error", metadata={
				"error": str(e),
				"error_type": type(e).__name__,
				"fail_open": True,
			})
			return None

	@staticmethod
	def _mark_grounding_result(*, context_strategy: Any, result: GroundingGuardResult) -> None:
		if not context_strategy or not hasattr(context_strategy, "mark_actual"):
			return
		context_strategy.mark_actual(
			grounding_mode=result.grounding_mode.value,
			grounding_passed=result.grounding_passed,
			grounding_action=result.grounding_action.value,
			grounding_reason=result.grounding_reason,
			guard_schema_version=result.guard_schema_version,
		)

	@staticmethod
	def _attach_grounding_result(*, mcp_context: Any, result: GroundingGuardResult) -> None:
		if not mcp_context or not result:
			return
		result_dict=result.model_dump(mode="json")
		try:
			setattr(mcp_context, "grounding_guard_result", result_dict)
		except Exception:
			if hasattr(mcp_context, "memory") and isinstance(getattr(mcp_context, "memory", None), dict):
				mcp_context.memory["_grounding_guard_result"]=result_dict

	@staticmethod
	def _grounding_result_to_dict(result: Optional[GroundingGuardResult]) -> Optional[Dict[str, Any]]:
		return result.model_dump(mode="json") if result else None

	@staticmethod
	def _strategy_to_dict(strategy: Any) -> Dict[str, Any]:
		"""Convert a strategy trace to its response-safe dict."""
		if hasattr(strategy, "to_response_dict"):
			return strategy.to_response_dict()
		if hasattr(strategy, "model_dump"):
			return strategy.model_dump()
		return ContextStrategyTrace().to_response_dict()

	@staticmethod
	def _cache_context_trace(*, cache_tier: str, cache_hit: bool,
							 base: Optional[Dict[str, Any]] = None) -> ContextStrategyTrace:
		"""Build a live strategy trace object for cache paths that skip planning."""
		trace=ContextStrategyTrace(**base) if isinstance(base, dict) else ContextStrategyTrace()
		trace.mark_actual(cache_hit=cache_hit, cache_tier=cache_tier, tools_skipped=True)
		return trace

	@classmethod
	def _cache_context_strategy(cls, *, cache_tier: str, cache_hit: bool,
								base: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
		"""Return the response-safe cache strategy contract."""
		return cls._cache_context_trace(
			cache_tier=cache_tier,
			cache_hit=cache_hit,
			base=base,
		).to_response_dict()

	@staticmethod
	def _build_public_response(*, request: Request, tracker: Any, response_text: str,
							   response_mode: str, context_strategy: Dict[str, Any],
							   debug_logs: Sequence[str], tool_results: Sequence[Any],
							   combined_token_usage: Optional[Dict[str, Any]],
							   preferred_tools: Optional[Sequence[str]] = None) -> CEResponseData:
		stage_metadata=getattr(getattr(tracker, "context", None), "stage_metadata", {}) or {}
		kb_stage_metadata=stage_metadata.get("kb_refinement", {}) or {}
		pass2_usage=kb_stage_metadata.get("pass2_token_usage")
		trace_id=getattr(getattr(tracker, "context", None), "trace_id", None)
		tools_used=extract_tools_used(tool_results, preferred_tools=preferred_tools)
		sources=extract_source_refs(tool_results)
		filters=getattr(request, "filters", None) or {}
		document_scoped=has_trusted_document_scope(request) or bool(filters.get("document_id"))
		if document_scoped and tools_used and not sources:
			logger.warning(
				"Document-scoped response has no typed source refs",
				component="ContextEngineService",
				business_id=request.business_id,
				session_id=getattr(request, "session_id", None),
				request_id=getattr(request, "request_id", None),
				trace_id=trace_id,
				tool_count=len(tools_used),
				tool_names=tools_used[:8],
				source_count=0,
			)

		return CEResponseData(
			request_id=getattr(request, "request_id", None),
			trace_id=trace_id,
			response=response_text,
			response_mode=response_mode or "auto",
			structured_data=build_structured_data(response_text, response_mode),
			tools_used=tools_used,
			sources=sources,
			token_usage=TokenUsageSummary.from_usage(
				combined_usage=combined_token_usage,
				pass2_usage=pass2_usage,
			),
			context_strategy=context_strategy or ContextStrategyTrace().to_response_dict(),
			execution_warnings=[
				w.model_dump()
				for w in getattr(tracker, "warnings", [])
				if getattr(w, "severity", "warning") != "info"
			],
			debug_logs=list(debug_logs or []),
		)
