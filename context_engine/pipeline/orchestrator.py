# context_engine/pipeline/orchestrator.py
"""Context Engine single-turn pipeline orchestrator."""

from typing import Dict, Any, Optional, Sequence

from context_engine.exceptions.base import ContextEngineException
from context_engine.grounding.protocols import (
	AnswerGroundingGuardProtocol,
	GroundingEvidenceExtractorProtocol,
	GroundingModeDeriverProtocol,
)
from context_engine.memory.session_memory.protocols import SessionMemoryStoreProtocol
from context_engine.grounding.models import GroundingGuardResult
from context_engine.models.mcp_response import CEResponseData, InternalResponseBundle
from context_engine.models.request import Request
from context_engine.observability.protocols import TelemetryProtocol
from context_engine.phases.protocols import (
	KBRefinementPhaseProtocol,
	LLMPhaseProtocol,
	PostLLMPhaseProtocol,
	PreLLMPhaseProtocol,
)
from context_engine.pipeline.recipes.semantic_cache_continuation import SemanticCacheHitMixin
from context_engine.pipeline.recipes.structured_extraction.response_builder import (
	build_structured_passthrough_response,
	is_raw_structured_extraction,
)
from context_engine.pipeline.response_builder import (
	build_public_response,
	cache_context_strategy,
	cache_context_trace,
	extract_tool_messages,
	internal_tool_messages,
	strategy_to_dict,
)
from context_engine.pipeline.steps.answer_grounding import AnswerGroundingStep
from shared_layer.logging import log_operation


class ContextEnginePipelineOrchestrator(SemanticCacheHitMixin):
	"""
	Coordinate the canonical single-turn query pipeline.

	The orchestrator owns ordering only: semantic-cache continuation, Pre-LLM
	recipe, structured-extraction passthrough, LLM synthesis, KB refinement,
	grounding, PostLLM dispatch, and public response construction.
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
		Initialize the Context Engine pipeline orchestrator.
		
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
		self._grounding_step=AnswerGroundingStep(
			grounding_guard=grounding_guard,
			grounding_mode_deriver=grounding_mode_deriver,
			grounding_evidence_extractor=grounding_evidence_extractor,
		)
	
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
		return extract_tool_messages(messages)

	@staticmethod
	def _internal_tool_messages(pre_llm_result) -> list:
		return internal_tool_messages(pre_llm_result)

	async def _run_grounding_guard(self, *, request: Request, llm_result: Any, context_strategy: Any,
								   mcp_context: Any, tool_messages: Sequence[Any],
								   tool_stage_summary: Dict[str, Any], response_mode: str,
								   pass1_response_text: Optional[str], tracker: Any,
								   cache_tier: Optional[str]) -> Optional[GroundingGuardResult]:
		return await self._grounding_step.run(
			request=request,
			llm_result=llm_result,
			context_strategy=context_strategy,
			mcp_context=mcp_context,
			tool_messages=tool_messages,
			tool_stage_summary=tool_stage_summary,
			response_mode=response_mode,
			pass1_response_text=pass1_response_text,
			tracker=tracker,
			cache_tier=cache_tier,
		)

	@staticmethod
	def _mark_grounding_result(*, context_strategy: Any, result: GroundingGuardResult) -> None:
		AnswerGroundingStep._mark_grounding_result(context_strategy=context_strategy, result=result)

	@staticmethod
	def _attach_grounding_result(*, mcp_context: Any, result: GroundingGuardResult) -> None:
		AnswerGroundingStep._attach_grounding_result(mcp_context=mcp_context, result=result)

	@staticmethod
	def _grounding_result_to_dict(result: Optional[GroundingGuardResult]) -> Optional[Dict[str, Any]]:
		return AnswerGroundingStep.result_to_dict(result)

	@staticmethod
	def _strategy_to_dict(strategy: Any) -> Dict[str, Any]:
		return strategy_to_dict(strategy)

	@staticmethod
	def _cache_context_trace(*, cache_tier: str, cache_hit: bool,
							 base: Optional[Dict[str, Any]] = None):
		return cache_context_trace(cache_tier=cache_tier, cache_hit=cache_hit, base=base)

	@classmethod
	def _cache_context_strategy(cls, *, cache_tier: str, cache_hit: bool,
								base: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
		return cache_context_strategy(cache_tier=cache_tier, cache_hit=cache_hit, base=base)

	@staticmethod
	def _build_public_response(*, request: Request, tracker: Any, response_text: str,
							   response_mode: str, context_strategy: Dict[str, Any],
							   debug_logs: Sequence[str], tool_results: Sequence[Any],
							   combined_token_usage: Optional[Dict[str, Any]],
							   preferred_tools: Optional[Sequence[str]] = None) -> CEResponseData:
		return build_public_response(
			request=request,
			tracker=tracker,
			response_text=response_text,
			response_mode=response_mode,
			context_strategy=context_strategy,
			debug_logs=debug_logs,
			tool_results=tool_results,
			combined_token_usage=combined_token_usage,
			preferred_tools=preferred_tools,
		)
