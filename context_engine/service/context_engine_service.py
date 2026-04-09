# context_engine/service/context_engine_service.py
"""
Context Engine Service - Lean orchestration layer.

This service coordinates the three-phase pipeline:
1. PRE-LLM: Load context, assemble MCP context, execute tools, build prompt
2. LLM CALL: Invoke the language model
3. POST-LLM: Persist session memory and business summaries

All phases are injectable via protocols, enabling easy extension and testing.
"""

from typing import Dict, Any

from context_engine.core.interfaces import TelemetryProtocol
from context_engine.core.phases import (PreLLMPhaseProtocol, LLMPhaseProtocol, PostLLMPhaseProtocol,
										KBRefinementPhaseProtocol, )
from context_engine.exceptions.base import ContextEngineException
from context_engine.models.request import Request
from shared_layer.logging import log_operation, StructuredLogger

logger=StructuredLogger.get_logger("context-engine")


class ContextEngineService:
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
				 kb_refinement_phase: KBRefinementPhaseProtocol = None, ):
		"""
		Initialize the Context Engine Service.
		
		Args:
			pre_llm_phase: Phase for context loading, assembly, tools, prompt
			llm_phase: Phase for LLM invocation
			post_llm_phase: Phase for persistence (async)
			telemetry: Telemetry coordinator for logging and metrics
			kb_refinement_phase: Optional KB refinement phase (two-pass architecture)
		"""
		self.pre_llm_phase=pre_llm_phase
		self.llm_phase=llm_phase
		self.post_llm_phase=post_llm_phase
		self.telemetry=telemetry
		self.kb_refinement_phase=kb_refinement_phase
	
	@log_operation(component="ContextEngineService")
	async def process_request(self, request: Request, trace_id: str = None) -> Dict[str, Any]:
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
				# ───────────────────────────────────────────────────────────────
				# PRE-LLM PHASE
				# ───────────────────────────────────────────────────────────────
				pre_llm_result=await self.pre_llm_phase.execute(request, tracker)
				
				# ───────────────────────────────────────────────────────────────
				# LLM PHASE
				# ───────────────────────────────────────────────────────────────
				llm_result=await self.llm_phase.execute(pre_llm_result.final_messages, pre_llm_result.mcp_context,
														tracker)
				
				# ───────────────────────────────────────────────────────────────
				# KB REFINEMENT PHASE (conditional — two-pass architecture)
				# Only runs when user selected KB templates/exemplars/checklists.
				# Takes Pass 1 output and reformats it using the KB template.
				# ───────────────────────────────────────────────────────────────
				kb_context=getattr(pre_llm_result.mcp_context, "kb_context", None)
				if (self.kb_refinement_phase and kb_context and self.kb_refinement_phase.should_refine(kb_context,
																									   llm_result.response_text)):
					llm_result=await self.kb_refinement_phase.execute(original_response=llm_result.response_text,
																	  kb_context=kb_context, tracker=tracker, )
				
				# ───────────────────────────────────────────────────────────────
				# POST-LLM PHASE (async, non-blocking)
				# ───────────────────────────────────────────────────────────────
				await self.post_llm_phase.execute(request, llm_result, pre_llm_result, tracker)
				
				# ───────────────────────────────────────────────────────────────
				# RETURN RESPONSE
				# ───────────────────────────────────────────────────────────────
				response_mode=getattr(pre_llm_result.mcp_context, "response_mode", None)
				
				tracker.complete(response=llm_result.response_text, status="success",
								 metadata={"response_mode": response_mode})
				
				return {"response": llm_result.response_text, "response_mode": response_mode,
						"debug_logs": pre_llm_result.debug_logs if request.debug else [],
						"execution_warnings": [w.model_dump() for w in tracker.warnings]}
			
			except ContextEngineException:
				# Re-raise domain exceptions (already have context)
				tracker.complete(status="error")
				raise
			except Exception as e:
				# Wrap unexpected exceptions
				tracker.log_error(e, stage="request_processing")
				tracker.complete(status="error")
				raise ContextEngineException(message=f"Request processing failed: {str(e)}", stage="request_processing",
											 component="ContextEngineService", cause=e)