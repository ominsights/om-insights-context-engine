# context_engine/pipeline/orchestrator.py
"""Context Engine single-turn pipeline orchestrator."""

from typing import Any, Optional

from context_engine.exceptions.base import ContextEngineException
from context_engine.grounding.protocols import (
	AnswerGroundingGuardProtocol,
	GroundingEvidenceExtractorProtocol,
	GroundingModeDeriverProtocol,
)
from context_engine.memory.session_memory.protocols import SessionMemoryStoreProtocol
from context_engine.models.mcp_response import InternalResponseBundle
from context_engine.models.request import Request
from context_engine.observability.protocols import TelemetryProtocol
from context_engine.pipeline.phases.protocols import (
	KBRefinementPhaseProtocol,
	LLMPhaseProtocol,
	PostLLMPhaseProtocol,
	PreLLMPhaseProtocol,
)
from context_engine.pipeline.recipes.query import QueryPipelineRecipe
from context_engine.pipeline.recipes.semantic_cache_continuation import SemanticCacheContinuationRecipe
from context_engine.pipeline.steps.answer_grounding import AnswerGroundingStep
from shared_layer.logging import log_operation


class ContextEnginePipelineOrchestrator:
	"""
	Coordinate the canonical single-turn query pipeline.

	The orchestrator owns request tracking and recipe selection only. Query,
	structured-extraction passthrough, semantic-cache continuation, grounding,
	and response construction live in named recipes/steps.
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
		self._query_recipe=QueryPipelineRecipe(
			pre_llm_phase=pre_llm_phase,
			llm_phase=llm_phase,
			post_llm_phase=post_llm_phase,
			kb_refinement_phase=kb_refinement_phase,
			grounding_step=self._grounding_step,
		)
		self._semantic_cache_continuation=SemanticCacheContinuationRecipe(
			llm_phase=llm_phase,
			post_llm_phase=post_llm_phase,
			session_memory_store=session_memory_store,
			summarization_language_model=summarization_language_model,
			grounding_step=self._grounding_step,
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
					return await self._semantic_cache_continuation.run(
						request=request,
						session_payload=session_payload,
						tracker=tracker,
					)
				
				return await self._query_recipe.run(request=request, tracker=tracker)
			
			except ContextEngineException:
				tracker.complete(status="error")
				raise
			except Exception as e:
				tracker.log_error(e, stage="request_processing")
				tracker.complete(status="error")
				raise ContextEngineException(message=f"Request processing failed: {str(e)}", stage="request_processing",
											 component="ContextEngineService", cause=e)
