"""Structural answer-grounding pipeline step for conversational query recipes."""

from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.protocols import PipelineStepProtocol, StepContract
from context_engine.pipeline.executors.grounding import (
    GroundingGuardExecutor,
)


class AnswerGroundingStep(PipelineStepProtocol):
    """Run the no-IO structural guard after KB refinement and before response build."""

    name = "answer_grounding"
    contract = StepContract(
        name=name,
        requires=frozenset({"request", "llm_result", "pre_llm_result", "tracker"}),
        provides=frozenset({"grounding_result"}),
        failure_policy="degrade",
        stage_name="answer_grounding",
    )

    def __init__(self, grounding_guard_executor: GroundingGuardExecutor):
        self.grounding_guard_executor = grounding_guard_executor

    def should_run(self, context: PipelineContext) -> bool:
        return context.response_bundle is None and context.llm_result is not None

    async def execute(self, context: PipelineContext) -> PipelineContext:
        context.grounding_result = await self.grounding_guard_executor.run(
            request=context.request,
            llm_result=context.llm_result,
            context_strategy=context.context_strategy,
            mcp_context=context.pre_llm_result.mcp_context,
            tool_messages=context.evidence_messages,
            tool_stage_summary=getattr(
                context.pre_llm_result.mcp_context, "_tool_stage_summary", {}
            )
            or {},
            response_mode=context.response_mode,
            pass1_response_text=context.pass1_response_text
            if context.kb_refinement_triggered
            else None,
            tracker=context.tracker,
            cache_tier=context.cache_tier,
        )
        return context
