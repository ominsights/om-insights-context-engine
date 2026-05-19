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
