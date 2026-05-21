"""Structural grounding guard executor used by answer-grounding recipe steps."""

from typing import Any, Dict, Optional, Sequence

from context_engine.grounding.models import (
    GroundingEvaluationInput,
    GroundingGuardResult,
)
from context_engine.grounding.protocols import (
    AnswerGroundingGuardProtocol,
    GroundingEvidenceExtractorProtocol,
    GroundingModeDeriverProtocol,
)
from context_engine.models.request import Request
from context_engine.pipeline.response_builder import strategy_to_dict
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine")


class GroundingGuardExecutor:
    """Run the structural grounding guard without network IO and fail open on errors."""

    def __init__(
        self,
        *,
        grounding_guard: Optional[AnswerGroundingGuardProtocol],
        grounding_mode_deriver: Optional[GroundingModeDeriverProtocol],
        grounding_evidence_extractor: Optional[GroundingEvidenceExtractorProtocol],
    ):
        self.grounding_guard = grounding_guard
        self.grounding_mode_deriver = grounding_mode_deriver
        self.grounding_evidence_extractor = grounding_evidence_extractor

    async def run(
        self,
        *,
        request: Request,
        llm_result: Any,
        context_strategy: Any,
        mcp_context: Any,
        tool_messages: Sequence[Any],
        tool_stage_summary: Dict[str, Any],
        response_mode: str,
        pass1_response_text: Optional[str],
        tracker: Any,
        cache_tier: Optional[str],
    ) -> Optional[GroundingGuardResult]:
        """Run grounding evaluation without changing response text."""
        if not (
            self.grounding_guard
            and self.grounding_mode_deriver
            and self.grounding_evidence_extractor
        ):
            return None

        trace_id = getattr(getattr(tracker, "context", None), "trace_id", None)
        tracker.start_stage("grounding_guard")
        try:
            grounding_mode = self.grounding_mode_deriver.derive(
                request,
                context_strategy=context_strategy,
                mcp_context=mcp_context,
            )
            evidence = self.grounding_evidence_extractor.extract(
                tool_messages=tool_messages,
                tool_stage_summary=tool_stage_summary,
                request_filters=getattr(request, "filters", None) or {},
            )
            evaluation_input = GroundingEvaluationInput(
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
                context_strategy=strategy_to_dict(context_strategy),
                evidence=evidence,
                cache_tier=cache_tier,
            )
            result = await self.grounding_guard.evaluate(evaluation_input)
            self._mark_grounding_result(
                context_strategy=context_strategy, result=result
            )
            self._attach_grounding_result(mcp_context=mcp_context, result=result)
            tracker.end_stage(
                "grounding_guard",
                metadata={
                    "grounding_mode": result.grounding_mode.value,
                    "grounding_passed": result.grounding_passed,
                    "grounding_action": result.grounding_action.value,
                    "grounding_reason": result.grounding_reason,
                    "tool_result_count": evidence.tool_result_count,
                    "usable_evidence_count": evidence.usable_evidence_count,
                    "guard_schema_version": result.guard_schema_version,
                },
            )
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
            tracker.end_stage(
                "grounding_guard",
                status="error",
                metadata={
                    "error": str(e),
                    "error_type": type(e).__name__,
                    "fail_open": True,
                },
            )
            return None

    @staticmethod
    def result_to_dict(
        result: Optional[GroundingGuardResult],
    ) -> Optional[Dict[str, Any]]:
        """Serialize a grounding result for cache/eval payloads."""
        return result.model_dump(mode="json") if result else None

    @staticmethod
    def _mark_grounding_result(
        *, context_strategy: Any, result: GroundingGuardResult
    ) -> None:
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
    def _attach_grounding_result(
        *, mcp_context: Any, result: GroundingGuardResult
    ) -> None:
        if not mcp_context or not result:
            return
        result_dict = result.model_dump(mode="json")
        try:
            setattr(mcp_context, "grounding_guard_result", result_dict)
        except Exception:
            if hasattr(mcp_context, "memory") and isinstance(
                getattr(mcp_context, "memory", None), dict
            ):
                mcp_context.memory["_grounding_guard_result"] = result_dict
