"""KB refinement step for conversational query recipes."""

from typing import Any

from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.executors.protocols import KBRefinementExecutorProtocol
from context_engine.pipeline.protocols import PipelineStepProtocol, StepContract


class KBRefinementStep(PipelineStepProtocol):
    """Run optional Pass 2 KB refinement with the existing fail-open executor."""

    name = "kb_refinement"
    contract = StepContract(
        name=name,
        requires=frozenset({"llm_result", "pre_llm_result", "tracker"}),
        provides=frozenset(
            {"llm_result", "kb_refinement_triggered", "context_strategy"}
        ),
        failure_policy="degrade",
        stage_name="kb_refinement",
    )

    def __init__(self, kb_refinement_executor: KBRefinementExecutorProtocol | None):
        self.kb_refinement_executor = kb_refinement_executor

    def should_run(self, context: PipelineContext) -> bool:
        if (
            context.response_bundle is not None
            or not self.kb_refinement_executor
            or not context.llm_result
        ):
            return False
        kb_context = self._kb_context(context)
        if not kb_context:
            return False
        return bool(
            self.kb_refinement_executor.should_refine(
                kb_context,
                context.llm_result.response_text,
                response_mode=context.response_mode,
            )
        )

    async def execute(self, context: PipelineContext) -> PipelineContext:
        original_response = context.pass1_response_text
        degraded_reason = self._degraded_prerequisite_reason(context)
        if degraded_reason:
            context.tracker.start_stage("kb_refinement")
            context.tracker.add_warning(
                "KB_REFINEMENT_SKIPPED_DEGRADED_INPUT",
                "KB refinement skipped because Pass 1 already had degraded evidence or tool execution.",
                "kb_refinement",
                "info",
            )
            context.tracker.end_stage(
                "kb_refinement",
                status="skipped",
                metadata={"skipped": degraded_reason},
            )
            self._mark_skipped_context_strategy(context=context, reason=degraded_reason)
            return context
        context.llm_result = await self.kb_refinement_executor.execute(
            original_response=original_response,
            kb_context=self._kb_context(context),
            tracker=context.tracker,
            response_mode=context.response_mode,
            evidence_messages=context.evidence_messages,
            prior_token_usage=context.llm_result.token_usage,
        )
        context.kb_refinement_triggered = True
        context.tracker.record_metric("token_usage", context.llm_result.token_usage)
        self._mark_context_strategy(
            context=context, original_response=original_response
        )
        return context

    @staticmethod
    def _kb_context(context: PipelineContext) -> Any:
        return getattr(context.pre_llm_result.mcp_context, "kb_context", None)

    @staticmethod
    def _degraded_prerequisite_reason(context: PipelineContext) -> str | None:
        strategy_actual = KBRefinementStep._strategy_actual_dict(context)
        blocked_tools = strategy_actual.get("blocked_tools") or []
        if blocked_tools:
            return "blocked_tools"
        degraded_codes = {
            "EVIDENCE_SCOPE_REQUIRED",
            "EVIDENCE_INSUFFICIENT",
            "EVIDENCE_UNAVAILABLE",
            "PROVIDER_UNAVAILABLE",
            "PLANNER_INVALID",
            "TOOL_EXECUTION_TIMEOUT",
            "TOOL_EXECUTION_FAILED",
            "TOOL_REQUIRED_ARTIFACT_MISSING",
        }
        for warning in getattr(context.tracker, "warnings", []) or []:
            code = getattr(warning, "code", None)
            severity = getattr(warning, "severity", None)
            if isinstance(warning, dict):
                code = warning.get("code")
                severity = warning.get("severity")
            if str(code or "").upper() in degraded_codes:
                return str(code).lower()
            if severity == "degraded":
                return "degraded_warning"
        return None

    @staticmethod
    def _strategy_actual_dict(context: PipelineContext) -> dict[str, Any]:
        actual = getattr(getattr(context, "context_strategy", None), "actual", None)
        if isinstance(actual, dict):
            return actual
        if hasattr(actual, "model_dump"):
            dumped = actual.model_dump()
            return dumped if isinstance(dumped, dict) else {}
        return {}

    @staticmethod
    def _mark_context_strategy(
        *, context: PipelineContext, original_response: str
    ) -> None:
        if not context.context_strategy or not hasattr(
            context.context_strategy, "mark_actual"
        ):
            return

        refinement_accepted = context.llm_result.response_text != original_response
        kb_stage_meta = {}
        for stage in getattr(context.tracker, "_stages", []):
            if stage.get("name") == "kb_refinement":
                kb_stage_meta = stage.get("metadata", {})
                break

        context.context_strategy.mark_actual(
            kb_refinement_triggered=True,
            kb_refinement_accepted=refinement_accepted,
            kb_refinement_rejection_reason=kb_stage_meta.get("error"),
            kb_refinement_confidence=kb_stage_meta.get("validation", {}).get(
                "confidence"
            ),
            kb_refinement_template_coverage_pct=kb_stage_meta.get(
                "template_coverage_pct"
            ),
            kb_refinement_missing_fields=kb_stage_meta.get(
                "missing_template_fields", []
            ),
            kb_refinement_pass2_tokens=kb_stage_meta.get("pass2_token_usage", {}).get(
                "total", 0
            ),
        )

    @staticmethod
    def _mark_skipped_context_strategy(*, context: PipelineContext, reason: str) -> None:
        if not context.context_strategy or not hasattr(
            context.context_strategy, "mark_actual"
        ):
            return
        context.context_strategy.mark_actual(
            kb_refinement_triggered=False,
            kb_refinement_accepted=False,
            kb_refinement_rejection_reason=reason,
            kb_refinement_pass2_tokens=0,
        )
