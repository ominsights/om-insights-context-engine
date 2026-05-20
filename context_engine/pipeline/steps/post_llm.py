"""Post-LLM dispatch step for conversational query recipes."""

from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.completion_metadata import build_completion_metadata
from context_engine.pipeline.executors.protocols import PostLLMExecutorProtocol
from context_engine.pipeline.protocols import PipelineStepProtocol, StepContract


class PostLLMStep(PipelineStepProtocol):
    """Run non-blocking PostLLM dispatch and complete the tracker."""

    name = "post_llm"
    contract = StepContract(
        name=name,
        requires=frozenset({"request", "llm_result", "pre_llm_result", "tracker"}),
        provides=frozenset({"post_llm_dispatched"}),
        stage_name="post_llm",
    )

    def __init__(self, post_llm_executor: PostLLMExecutorProtocol):
        self.post_llm_executor = post_llm_executor

    def should_run(self, context: PipelineContext) -> bool:
        return context.response_bundle is None and context.llm_result is not None

    async def execute(self, context: PipelineContext) -> PipelineContext:
        await self.post_llm_executor.execute(
            context.request,
            context.llm_result,
            context.pre_llm_result,
            context.tracker,
        )
        completion_metadata = build_completion_metadata(
            context,
            extra=context.tracker_completion_metadata
            or {"response_mode": context.response_mode},
        )
        context.tracker.complete(
            response=context.llm_result.response_text,
            status="success",
            metadata=completion_metadata,
        )
        return context
