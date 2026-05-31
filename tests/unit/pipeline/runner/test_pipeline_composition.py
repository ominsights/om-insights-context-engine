"""Regression coverage for Python-composed CE pipeline recipes."""

import asyncio
import ast
from dataclasses import dataclass
from pathlib import Path

import pytest

from context_engine.fusion.assembly.mcp_context_assembler import (
    DefaultMCPContextAssembler,
)
from context_engine.models.phase_results import PreLLMResult
from context_engine.models.request import Request
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.parallel import ParallelStepGroup
from context_engine.pipeline.protocols import PipelineContractError, StepContract
from context_engine.pipeline.registry import StepRegistry
from context_engine.pipeline.recipes.conversational_query import (
    ConversationalQueryRecipe,
    build_conversational_query_pre_llm_runner,
)
from context_engine.pipeline.recipes.conversational_semantic_cache_continuation import (
    ConversationalSemanticCacheContinuationRecipe,
    build_conversational_semantic_cache_pre_llm_runner,
)
from context_engine.pipeline.recipes.structured_extraction import (
    StructuredExtractionRecipe,
    build_structured_extraction_pre_llm_runner,
)
from context_engine.pipeline.runner import PipelineRunner
from context_engine.pipeline.executors.grounding import (
    GroundingGuardExecutor,
)
from context_engine.pipeline.steps.pre_llm import (
    KnowledgeBaseLoadingStep,
    SessionMemoryLoadingStep,
)
from context_engine.pipeline.steps.run_pre_llm_profile import (
    PreLLMProfileOutputContract,
    RunPreLLMProfileStep,
)


@dataclass
class _Step:
    name: str
    calls: list[str]
    enabled: bool = True
    contract: StepContract | None = None

    def should_run(self, context: PipelineContext) -> bool:
        return self.enabled

    async def execute(self, context: PipelineContext) -> PipelineContext:
        self.calls.append(self.name)
        return context


def _conversational_pre_llm_runner() -> PipelineRunner:
    return build_conversational_query_pre_llm_runner(
        context_loader=object(),
        parallel_loader=object(),
        mcp_assembler=object(),
        tool_executor=object(),
        prompt_builder=object(),
        context_plan_refiner=None,
        context_needs_detector=None,
        scope_continuity_resolver=None,
    )


def _structured_pre_llm_runner() -> PipelineRunner:
    return build_structured_extraction_pre_llm_runner(
        mcp_assembler=object(),
        tool_executor=object(),
        context_needs_detector=None,
    )


def _semantic_cache_pre_llm_runner() -> PipelineRunner:
    return build_conversational_semantic_cache_pre_llm_runner(
        session_memory_store=None,
        summarization_language_model=None,
    )


def _grounding_executor() -> GroundingGuardExecutor:
    return GroundingGuardExecutor(
        grounding_guard=None,
        grounding_mode_deriver=None,
        grounding_evidence_extractor=None,
    )


class _Tracker:
    def __init__(self):
        self.ended_stages: list[tuple[str, str, dict | None]] = []
        self.warnings: list[tuple] = []

    def start_stage(self, _stage):
        pass

    def end_stage(self, _stage, status="complete", metadata=None):
        self.ended_stages.append((_stage, status, metadata))
        pass

    def add_warning(self, *args, **_kwargs):
        self.warnings.append(args)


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


@pytest.mark.asyncio
async def test_parallel_step_group_runs_enabled_steps_concurrently():
    started = 0
    all_started = asyncio.Event()
    calls: list[str] = []

    class _BlockingStep:
        def __init__(self, name: str):
            self.name = name

        def should_run(self, _context):
            return True

        async def execute(self, context):
            nonlocal started
            started += 1
            if started == 2:
                all_started.set()
            await all_started.wait()
            calls.append(self.name)
            return context

    runner = PipelineRunner(
        name="test",
        steps=[
            ParallelStepGroup(
                name="parallel",
                steps=[_BlockingStep("a"), _BlockingStep("b")],
            )
        ],
    )

    request = type("Request", (), {"query": "hello"})()
    context = PipelineContext(request=request, tracker=_Tracker())

    assert await asyncio.wait_for(runner.run(context), timeout=0.2) is context
    assert sorted(calls) == ["a", "b"]


@pytest.mark.asyncio
async def test_parallel_step_group_closes_stage_on_child_failure():
    calls: list[str] = []

    class _FailingStep:
        name = "failing"

        def should_run(self, _context):
            return True

        async def execute(self, _context):
            raise RuntimeError("boom")

    class _SiblingStep:
        name = "sibling"

        def should_run(self, _context):
            return True

        async def execute(self, context):
            await asyncio.sleep(0)
            calls.append("sibling_completed")
            return context

    tracker = _Tracker()
    runner = PipelineRunner(
        name="test",
        steps=[
            ParallelStepGroup(
                name="parallel",
                stage_name="parallel_stage",
                steps=[_FailingStep(), _SiblingStep()],
                metadata_builder=lambda _context: {"loaded": False},
            )
        ],
    )

    request = type("Request", (), {"query": "hello"})()
    context = PipelineContext(request=request, tracker=tracker)

    with pytest.raises(RuntimeError, match="boom"):
        await runner.run(context)

    assert calls == ["sibling_completed"]
    assert tracker.ended_stages == [
        ("parallel_stage", "failed", {"loaded": False, "error": "boom"})
    ]


@pytest.mark.asyncio
async def test_parallel_step_group_applies_child_timeout_contracts():
    calls: list[str] = []

    class _SlowOptionalStep:
        name = "slow_child"
        contract = StepContract(
            name=name,
            failure_policy="warn_continue",
            timeout_ms=1,
        )

        def should_run(self, _context):
            return True

        async def execute(self, context):
            await asyncio.sleep(0.05)
            calls.append(self.name)
            return context

    class _FastStep:
        name = "fast_child"

        def should_run(self, _context):
            return True

        async def execute(self, context):
            calls.append(self.name)
            return context

    tracker = _Tracker()
    runner = PipelineRunner(
        name="parallel_timeout",
        steps=[
            ParallelStepGroup(
                name="parallel",
                steps=[_SlowOptionalStep(), _FastStep()],
            )
        ],
    )
    request = type("Request", (), {"query": "hello"})()
    context = PipelineContext(request=request, tracker=tracker)

    result = await runner.run(context)

    assert result is context
    assert calls == ["fast_child"]
    assert tracker.warnings[0][0] == "PIPELINE_STEP_TIMEOUT"
    assert tracker.warnings[0][2] == "slow_child"


def test_conversational_query_pre_llm_profile_preserves_canonical_step_order():
    runner = build_conversational_query_pre_llm_runner(
        context_loader=object(),
        parallel_loader=object(),
        mcp_assembler=object(),
        tool_executor=object(),
        prompt_builder=object(),
        context_plan_refiner=None,
        context_needs_detector=None,
        scope_continuity_resolver=None,
    )

    assert runner.name == "conversational_query_pre_llm"
    assert [step.name for step in runner.steps] == [
        "context_needs",
        "context_loading",
        "scope_validation_apply",
        "record_context_memory",
        "scope_continuity",
        "context_plan_refinement",
        "mcp_context_assembly",
        "tool_execution",
        "prompt_build",
    ]
    assert [step.name for step in runner.steps[1].steps] == [
        "session_memory_loading",
        "knowledge_base_loading",
        "cross_session_loading",
        "scope_validation",
    ]


def test_structured_extraction_pre_llm_profile_is_lean_tool_only_path():
    runner = _structured_pre_llm_runner()

    assert runner.name == "structured_extraction_pre_llm"
    assert [step.name for step in runner.steps] == [
        "context_needs",
        "scope_validation",
        "mcp_context_assembly",
        "tool_execution",
        "tool_result_pre_llm_result",
    ]
    assert "context_loading" not in [step.name for step in runner.steps]
    assert "prompt_build" not in [step.name for step in runner.steps]


@pytest.mark.asyncio
async def test_session_memory_loading_step_is_composable_without_kb_or_cross_session():
    class _Memory:
        moving_summary_buffer = ""
        chat_memory = type("ChatMemory", (), {"messages": []})()

    class _ContextLoader:
        store = object()
        language_model = object()

        async def load_session_context(self, **_kwargs):
            return _Memory(), {"restored": True}

    request = type(
        "Request",
        (),
        {
            "query": "document-only question",
            "business_id": "biz",
            "session_id": "session",
            "user_id": "user",
            "data_type": "general",
        },
    )()
    context = PipelineContext(request=request, tracker=_Tracker())
    runner = PipelineRunner(
        name="document_only", steps=[SessionMemoryLoadingStep(_ContextLoader())]
    )

    result = await runner.run(context)

    assert result.langchain_memory.chat_memory.messages == []
    assert result.session_context == {"restored": True}
    assert result.kb_entries == []
    assert result.cross_session_context == {}


def test_knowledge_base_loading_step_runs_only_when_context_needs_or_selected_entries_require_it():
    step = KnowledgeBaseLoadingStep(parallel_loader=object())
    request = type("Request", (), {"query": "hello", "metadata": {}})()
    context_needs = type("ContextNeeds", (), {"candidate_kb_needed": False})()
    context = PipelineContext(
        request=request, tracker=_Tracker(), context_needs=context_needs
    )

    assert step.should_run(context) is False

    context.context_needs = type("ContextNeeds", (), {"candidate_kb_needed": True})()
    assert step.should_run(context) is True

    context.context_needs = type("ContextNeeds", (), {"candidate_kb_needed": False})()
    context.request = type(
        "Request", (), {"query": "hello", "metadata": {"kb_entry_ids": ["kb_1"]}}
    )()
    assert step.should_run(context) is True

    context.context_needs = type("ContextNeeds", (), {"candidate_kb_needed": False})()
    context.request = type(
        "Request",
        (),
        {"query": "hello", "metadata": {"record_scope": {"kind": "matter", "id": "m1"}}},
    )()
    assert step.should_run(context) is True


def test_conversational_query_recipe_preserves_canonical_step_order_without_extraction_shortcut():
    recipe = ConversationalQueryRecipe(
        pre_llm_runner=_conversational_pre_llm_runner(),
        llm_executor=object(),
        post_llm_executor=object(),
        kb_refinement_executor=None,
        grounding_guard_executor=_grounding_executor(),
    )

    assert recipe._runner.name == "conversational_query"
    assert [step.name for step in recipe._runner.steps] == [
        "conversational_query_pre_llm",
        "llm_synthesis",
        "kb_refinement",
        "answer_grounding",
        "post_llm",
        "public_response",
    ]
    assert "structured_response" not in [step.name for step in recipe._runner.steps]


def test_semantic_cache_continuation_recipe_is_dedicated_cache_hit_path():
    recipe = ConversationalSemanticCacheContinuationRecipe(
        pre_llm_runner=_semantic_cache_pre_llm_runner(),
        llm_executor=object(),
        post_llm_executor=object(),
        grounding_guard_executor=_grounding_executor(),
    )

    assert recipe._runner.name == "conversational_semantic_cache_continuation"
    assert [step.name for step in recipe._runner.steps] == [
        "conversational_semantic_cache_pre_llm",
        "llm_synthesis",
        "answer_grounding",
        "post_llm",
        "public_response",
    ]
    assert "kb_refinement" not in [step.name for step in recipe._runner.steps]


@pytest.mark.asyncio
async def test_semantic_cache_pre_llm_profile_rejects_malformed_payload():
    context = PipelineContext(
        request=Request(
            request_id="req",
            business_id="biz",
            query="hello",
            metadata={"session_cache_payload": {"response": ["not", "text"]}},
        ),
        tracker=_Tracker(),
        recipe_name="conversational_semantic_cache_continuation",
    )

    with pytest.raises(RuntimeError, match="response.*string"):
        await _semantic_cache_pre_llm_runner().run(context)


def test_structured_extraction_recipe_is_dedicated_raw_json_path():
    recipe = StructuredExtractionRecipe(pre_llm_runner=_structured_pre_llm_runner())

    assert recipe._runner.name == "structured_extraction"
    assert [step.name for step in recipe._runner.steps] == [
        "structured_extraction_pre_llm",
        "structured_response",
    ]


@pytest.mark.asyncio
async def test_pre_llm_profile_step_rejects_missing_boundary_fields():
    class _BrokenProfileStep:
        name = "broken_profile"
        contract = StepContract(
            name=name,
            provides=frozenset({"pre_llm_result"}),
        )

        def should_run(self, _context):
            return True

        async def execute(self, context):
            context.pre_llm_result = PreLLMResult(
                final_messages=[],
                mcp_context=None,
                langchain_memory=None,
            )
            return context

    profile = PipelineRunner(
        name="broken_pre_llm",
        steps=[_BrokenProfileStep()],
    )
    step = RunPreLLMProfileStep(
        profile,
        name="broken_pre_llm",
        output_contract=PreLLMProfileOutputContract(
            required_context_fields=frozenset({"mcp_context", "tool_result"}),
            required_result_fields=frozenset({"mcp_context", "final_messages"}),
            non_empty_result_fields=frozenset({"final_messages"}),
        ),
    )
    context = PipelineContext(
        request=Request(request_id="req", business_id="biz", query="hello"),
        tracker=_Tracker(),
    )

    with pytest.raises(RuntimeError) as exc_info:
        await step.execute(context)

    message = str(exc_info.value)
    assert "Pre-LLM profile 'broken_pre_llm' did not satisfy output contract" in message
    assert "missing context field(s): mcp_context, tool_result" in message
    assert "missing pre_llm_result field(s): mcp_context" in message
    assert "empty pre_llm_result field(s): final_messages" in message


@pytest.mark.asyncio
async def test_pre_llm_profile_step_allows_lean_structured_output_contract():
    class _StructuredProfileStep:
        name = "structured_profile"
        contract = StepContract(
            name=name,
            provides=frozenset({"mcp_context", "tool_result", "pre_llm_result"}),
        )

        def should_run(self, _context):
            return True

        async def execute(self, context):
            context.mcp_context = object()
            context.tool_result = object()
            context.pre_llm_result = PreLLMResult(
                final_messages=[],
                mcp_context=context.mcp_context,
                langchain_memory=None,
            )
            return context

    profile = PipelineRunner(
        name="lean_structured_pre_llm",
        steps=[_StructuredProfileStep()],
    )
    step = RunPreLLMProfileStep(
        profile,
        name="structured_extraction_pre_llm",
        output_contract=PreLLMProfileOutputContract(
            required_context_fields=frozenset({"mcp_context", "tool_result"}),
            required_result_fields=frozenset({"mcp_context"}),
        ),
    )
    context = PipelineContext(
        request=Request(
            request_id="req",
            business_id="biz",
            query="extract",
            response_mode="raw_json",
        ),
        tracker=_Tracker(),
    )

    assert await step.execute(context) is context


@pytest.mark.asyncio
async def test_conversational_recipe_fails_at_profile_boundary_before_llm():
    class _BrokenConversationalProfile:
        name = "broken_conversational_profile"
        contract = StepContract(
            name=name,
            provides=frozenset({"pre_llm_result"}),
        )

        def should_run(self, _context):
            return True

        async def execute(self, context):
            context.pre_llm_result = PreLLMResult(
                final_messages=[],
                mcp_context=None,
                langchain_memory=None,
            )
            return context

    class _FailIfCalledLLM:
        called = False

        async def execute(self, *_args, **_kwargs):
            self.called = True
            raise AssertionError("LLM should not run after invalid Pre-LLM output")

    llm = _FailIfCalledLLM()
    recipe = ConversationalQueryRecipe(
        pre_llm_runner=PipelineRunner(
            name="broken_conversational_pre_llm",
            steps=[_BrokenConversationalProfile()],
        ),
        llm_executor=llm,
        post_llm_executor=object(),
        kb_refinement_executor=None,
        grounding_guard_executor=_grounding_executor(),
    )

    with pytest.raises(RuntimeError, match="did not satisfy output contract"):
        await recipe.run(
            request=Request(request_id="req", business_id="biz", query="hello"),
            tracker=_Tracker(),
        )

    assert llm.called is False


@pytest.mark.asyncio
async def test_structured_recipe_requires_tool_result_at_profile_boundary():
    class _BrokenStructuredProfile:
        name = "broken_structured_profile"
        contract = StepContract(
            name=name,
            provides=frozenset({"mcp_context", "pre_llm_result"}),
        )

        def should_run(self, _context):
            return True

        async def execute(self, context):
            context.mcp_context = object()
            context.pre_llm_result = PreLLMResult(
                final_messages=[],
                mcp_context=context.mcp_context,
                langchain_memory=None,
            )
            return context

    recipe = StructuredExtractionRecipe(
        pre_llm_runner=PipelineRunner(
            name="broken_structured_pre_llm",
            steps=[_BrokenStructuredProfile()],
        )
    )

    with pytest.raises(RuntimeError) as exc_info:
        await recipe.run(
            request=Request(
                request_id="req",
                business_id="biz",
                query="extract",
                response_mode="raw_json",
            ),
            tracker=_Tracker(),
        )

    assert "missing context field(s): tool_result" in str(exc_info.value)


def test_pipeline_runner_rejects_invalid_step_order_at_construction():
    with pytest.raises(PipelineContractError, match="requires missing field"):
        PipelineRunner(
            name="invalid",
            steps=[
                _Step(
                    "needs_missing",
                    [],
                    contract=StepContract(
                        name="needs_missing",
                        requires=frozenset({"missing_field"}),
                        provides=frozenset({"done"}),
                    ),
                )
            ],
        )


@pytest.mark.asyncio
async def test_pipeline_runner_records_step_latency_metric():
    calls: list[str] = []
    runner = PipelineRunner(name="timed", steps=[_Step("first", calls)])
    request = type("Request", (), {"query": "hello"})()
    tracker = type("Tracker", (), {"context": type("Context", (), {"metrics": {}})()})()
    context = PipelineContext(request=request, tracker=tracker)

    await runner.run(context)

    assert "first" in tracker.context.metrics["pipeline_step_latency_ms"]


@pytest.mark.asyncio
async def test_pipeline_runner_warn_continue_timeout_skips_step_with_warning():
    calls: list[str] = []

    class _SlowStep(_Step):
        async def execute(self, context: PipelineContext) -> PipelineContext:
            await asyncio.sleep(0.05)
            calls.append(self.name)
            return context

    tracker = _Tracker()
    runner = PipelineRunner(
        name="timeout_recipe",
        steps=[
            _SlowStep(
                "slow_optional",
                calls,
                contract=StepContract(
                    name="slow_optional",
                    failure_policy="warn_continue",
                    timeout_ms=1,
                ),
            ),
            _Step("after", calls),
        ],
    )
    request = type("Request", (), {"query": "hello"})()
    context = PipelineContext(request=request, tracker=tracker)

    result = await runner.run(context)

    assert result is context
    assert calls == ["after"]
    assert tracker.warnings[0][0] == "PIPELINE_STEP_TIMEOUT"
    assert tracker.warnings[0][2] == "slow_optional"


def test_universal_steps_do_not_import_recipe_packages():
    steps_root = Path(__file__).parents[4] / "context_engine" / "pipeline" / "steps"
    offenders: list[str] = []
    for path in steps_root.rglob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
                "context_engine.pipeline.recipes"
            ):
                offenders.append(f"{path.relative_to(steps_root)}:{node.module}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("context_engine.pipeline.recipes"):
                        offenders.append(f"{path.relative_to(steps_root)}:{alias.name}")

    assert offenders == []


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


def test_mcp_context_assembler_accepts_tool_only_profile_without_session_memory():
    request = Request(
        request_id="req-tool-only",
        business_id="biz-123",
        query="Extract obligations",
        response_mode="raw_json",
        active_tools=["legal_order_obligation_extraction"],
    )
    tracker = _Tracker()

    mcp_context = DefaultMCPContextAssembler().assemble(
        request=request,
        langchain_memory=None,
        business_resources=None,
        tracker=tracker,
    )

    assert mcp_context.history == []
    assert mcp_context.summary_memory == ""
    assert mcp_context.response_mode == "raw_json"
