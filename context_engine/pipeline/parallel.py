"""Composable parallel step group for Python pipeline recipes."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from typing import Any

from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.protocols import PipelineStepProtocol


class ParallelStepGroup(PipelineStepProtocol):
    """Run independent pipeline steps concurrently while behaving like one step."""

    def __init__(
        self,
        *,
        name: str,
        steps: Sequence[PipelineStepProtocol],
        stage_name: str | None = None,
        metadata_builder: Callable[[PipelineContext], dict[str, Any]] | None = None,
    ):
        self.name = name
        self.steps = tuple(steps)
        self.stage_name = stage_name
        self.metadata_builder = metadata_builder

    def should_run(self, context: PipelineContext) -> bool:
        return any(step.should_run(context) for step in self.steps)

    async def execute(self, context: PipelineContext) -> PipelineContext:
        enabled_steps = [step for step in self.steps if step.should_run(context)]
        if not enabled_steps:
            return context

        if self.stage_name:
            context.tracker.start_stage(self.stage_name)
        results = await asyncio.gather(
            *(step.execute(context) for step in enabled_steps),
            return_exceptions=True,
        )
        errors = [result for result in results if isinstance(result, Exception)]
        if errors:
            if self.stage_name:
                metadata = self._build_metadata(context)
                metadata["error"] = str(errors[0])
                context.tracker.end_stage(self.stage_name, status="failed", metadata=metadata)
            raise errors[0]
        if self.stage_name:
            context.tracker.end_stage(self.stage_name, metadata=self._build_metadata(context))
        return context

    def _build_metadata(self, context: PipelineContext) -> dict[str, Any]:
        if not self.metadata_builder:
            return {}
        return dict(self.metadata_builder(context) or {})
