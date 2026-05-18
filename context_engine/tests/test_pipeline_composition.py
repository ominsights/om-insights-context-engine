"""Regression coverage for Python-composed CE pipeline recipes."""

from dataclasses import dataclass

import pytest

from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.recipes.pre_llm import build_pre_llm_pipeline
from context_engine.pipeline.runner import PipelineRunner


@dataclass
class _Step:
    name: str
    calls: list[str]
    enabled: bool = True

    def should_run(self, context: PipelineContext) -> bool:
        return self.enabled

    async def execute(self, context: PipelineContext) -> PipelineContext:
        self.calls.append(self.name)
        return context


@pytest.mark.asyncio
async def test_pipeline_runner_executes_enabled_steps_in_order():
    calls: list[str] = []
    runner = PipelineRunner(
        name="test",
        steps=[
            _Step("first", calls),
            _Step("skipped", calls, enabled=False),
            _Step("second", calls),
        ],
    )

    request = type("Request", (), {"query": "hello"})()
    context = PipelineContext(request=request, tracker=object())

    assert await runner.run(context) is context
    assert calls == ["first", "second"]


def test_pre_llm_recipe_preserves_canonical_step_order():
    runner = build_pre_llm_pipeline(
        context_loader=object(),
        parallel_loader=object(),
        mcp_assembler=object(),
        tool_executor=object(),
        prompt_builder=object(),
        context_plan_refiner=None,
        context_needs_detector=None,
        active_focus_resolver=None,
    )

    assert runner.name == "pre_llm"
    assert [step.name for step in runner.steps] == [
        "context_needs",
        "session_and_resource_loading",
        "context_plan_refinement",
        "mcp_context_assembly",
        "tool_execution",
        "prompt_build",
    ]
