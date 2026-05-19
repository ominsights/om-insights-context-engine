"""Pipeline step that runs a named Pre-LLM profile runner."""

from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.protocols import PipelineStepProtocol
from context_engine.pipeline.runner import PipelineRunner


class RunPreLLMProfileStep(PipelineStepProtocol):
    """Run a recipe-owned Pre-LLM profile and require its result envelope."""

    def __init__(self, runner: PipelineRunner, *, name: str):
        self.runner = runner
        self.name = name
        self.contract = runner.contract.with_name(name)

    def should_run(self, context: PipelineContext) -> bool:
        return context.response_bundle is None

    async def execute(self, context: PipelineContext) -> PipelineContext:
        context = await self.runner.run(context)
        if context.pre_llm_result is None:
            raise RuntimeError(
                f"Pre-LLM profile '{self.runner.name}' completed without pre_llm_result"
            )
        return context
