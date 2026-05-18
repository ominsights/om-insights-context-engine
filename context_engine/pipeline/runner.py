"""Simple in-process runner for Python-composed Context Engine pipelines."""

from collections.abc import Sequence

from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.protocols import PipelineStepProtocol


class PipelineRunner:
    """Execute an ordered list of pipeline steps without adding behavior."""

    def __init__(self, *, name: str, steps: Sequence[PipelineStepProtocol]):
        self.name = name
        self.steps = tuple(steps)

    async def run(self, context: PipelineContext) -> PipelineContext:
        """Run enabled steps in order and return the final context."""
        for step in self.steps:
            if step.should_run(context):
                context = await step.execute(context)
        return context
