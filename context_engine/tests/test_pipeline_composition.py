"""Regression coverage for Python-composed CE pipeline recipes."""

from dataclasses import dataclass

import pytest

from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.registry import StepRegistry
from context_engine.pipeline.recipes.pre_llm import build_pre_llm_pipeline
from context_engine.pipeline.recipes.query import QueryPipelineRecipe
from context_engine.pipeline.runner import PipelineRunner
from context_engine.pipeline.steps.answer_grounding import AnswerGroundingStep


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


def test_query_recipe_preserves_canonical_step_order():
    recipe = QueryPipelineRecipe(
        pre_llm_phase=object(),
        llm_phase=object(),
        post_llm_phase=object(),
        kb_refinement_phase=None,
        grounding_step=AnswerGroundingStep(
            grounding_guard=None,
            grounding_mode_deriver=None,
            grounding_evidence_extractor=None,
        ),
    )

    assert recipe._runner.name == "query"
    assert [step.name for step in recipe._runner.steps] == [
        "query_pre_llm",
        "structured_passthrough",
        "llm_synthesis",
        "kb_refinement",
        "answer_grounding",
        "post_llm",
        "public_response",
    ]


def test_step_registry_resolves_named_factories_without_global_state():
    registry = StepRegistry()
    calls: list[str] = []

    registry.register("first", lambda: _Step("first", calls))

    step = registry.resolve("first")

    assert step.name == "first"
    assert registry.available() == ["first"]


def test_step_registry_rejects_ambiguous_or_unknown_names():
    registry = StepRegistry()
    registry.register("first", lambda: _Step("first", []))

    with pytest.raises(ValueError, match="already registered"):
        registry.register("first", lambda: _Step("duplicate", []))

    with pytest.raises(ValueError, match="required"):
        registry.register("", lambda: _Step("empty", []))

    with pytest.raises(KeyError, match="Unknown pipeline step"):
        registry.resolve("missing")
