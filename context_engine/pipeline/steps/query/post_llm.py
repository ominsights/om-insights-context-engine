"""Post-LLM dispatch step for the canonical query recipe."""

from context_engine.pipeline.phases.protocols import PostLLMPhaseProtocol
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.protocols import PipelineStepProtocol


class QueryPostLLMStep(PipelineStepProtocol):
    """Run the existing non-blocking PostLLM phase and complete the tracker."""

    name = "post_llm"

    def __init__(self, post_llm_phase: PostLLMPhaseProtocol):
        self.post_llm_phase = post_llm_phase

    def should_run(self, context: PipelineContext) -> bool:
        return context.response_bundle is None and context.llm_result is not None

    async def execute(self, context: PipelineContext) -> PipelineContext:
        await self.post_llm_phase.execute(
            context.request,
            context.llm_result,
            context.pre_llm_result,
            context.tracker,
        )
        context.tracker.complete(
            response=context.llm_result.response_text,
            status="success",
            metadata={"response_mode": context.response_mode},
        )
        return context
