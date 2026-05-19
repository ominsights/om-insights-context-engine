from types import SimpleNamespace

import pytest
from langchain_core.messages import HumanMessage, ToolMessage

from context_engine.cache.response.strategy_metadata import cache_context_strategy
from context_engine.cache.exact_cache_hit_hooks import (
    build_exact_cache_hit_hook_payload,
)
from context_engine.cache.response.hit_response_builder import (
    build_exact_cache_hit_bundle,
)
from context_engine.grounding.default_guard import DefaultAnswerGroundingGuard
from context_engine.grounding.evidence_extractor import GroundingEvidenceExtractor
from context_engine.grounding.mode_deriver import GroundingModeDeriver
from context_engine.models.context_strategy import ContextStrategyTrace
from context_engine.models.mcp_response import CEResponseData
from context_engine.models.phase_results import LLMResult, PreLLMResult
from context_engine.models.request import Request
from context_engine.pipeline.processor import RecipeRequestProcessor
from context_engine.pipeline.protocols import StepContract
from context_engine.pipeline.recipes.conversational_query import (
    ConversationalQueryRecipe,
)
from context_engine.pipeline.recipes.conversational_semantic_cache_continuation import (
    ConversationalSemanticCacheContinuationRecipe,
    build_conversational_semantic_cache_pre_llm_runner,
)
from context_engine.pipeline.executors.grounding import (
    GroundingGuardExecutor,
)


def _memory():
    return SimpleNamespace(
        chat_memory=SimpleNamespace(messages=[]),
        moving_summary_buffer="",
    )


def _tool_result_from(pre_llm):
    return SimpleNamespace(
        selection_message=None,
        tool_result_messages=[
            message
            for message in pre_llm.final_messages
            if isinstance(message, ToolMessage)
        ],
        tool_calls=[],
        tool_metadata_by_name={},
        execution_warnings=[],
        debug_logs=[],
    )


def _request(**overrides):
    data = {
        "request_id": "req-ground-service",
        "business_id": "biz-1",
        "user_id": "user-1",
        "session_id": "sess-1",
        "query": "What is the payment cap?",
        "filters": {"document_id": "doc-1"},
    }
    data.update(overrides)
    return Request(**data)


class _Tracker:
    def __init__(self):
        self.context = SimpleNamespace(trace_id="trace-ground", stage_metadata={})
        self.warnings = []
        self.stages = []

    def start_stage(self, stage):
        self.stages.append(("start", stage))

    def end_stage(self, stage, status="complete", metadata=None):
        self.stages.append(("end", stage, status, metadata or {}))

    def record_metric(self, key, value):
        pass

    def complete(self, **kwargs):
        self.completed = kwargs

    def log_error(self, error, stage=None, context=None):
        self.error = (error, stage, context)

    def add_warning(self, code, message, stage, severity="warning"):
        self.warnings.append(
            SimpleNamespace(
                code=code,
                message=message,
                stage=stage,
                severity=severity,
                model_dump=lambda: {
                    "code": code,
                    "message": message,
                    "stage": stage,
                    "severity": severity,
                },
            )
        )


class _Telemetry:
    def __init__(self):
        self.tracker = _Tracker()

    def track_request(self, request, trace_id=None):
        return self

    def __enter__(self):
        return self.tracker

    def __exit__(self, exc_type, exc, tb):
        return False


class _PreLLMRunner:
    def __init__(self, pre_llm):
        self.pre_llm = pre_llm
        self.name = "test_pre_llm"
        self.contract = StepContract(
            name=self.name,
            requires=frozenset({"request", "tracker"}),
            provides=frozenset(
                {
                    "pre_llm_result",
                    "mcp_context",
                    "tool_result",
                    "langchain_memory",
                    "final_messages",
                    "debug_logs",
                }
            ),
        )

    async def run(self, context):
        if self.pre_llm is None:
            raise AssertionError("Pre-LLM runner should not execute for this fixture")
        context.pre_llm_result = self.pre_llm
        context.mcp_context = self.pre_llm.mcp_context
        context.tool_result = _tool_result_from(self.pre_llm)
        context.langchain_memory = self.pre_llm.langchain_memory
        context.final_messages = self.pre_llm.final_messages
        context.debug_logs = self.pre_llm.debug_logs
        return context


class _LLM:
    def __init__(self, text):
        self.text = text
        self.calls = []

    async def execute(self, messages, context, tracker):
        self.calls.append(messages)
        return LLMResult(
            response_text=self.text, token_usage={"input": 1, "output": 2, "total": 3}
        )


class _Post:
    def __init__(self):
        self.calls = []

    async def execute(self, request, llm_result, pre_llm_result, tracker):
        self.calls.append((request, llm_result, pre_llm_result))


class _FailingGuard:
    async def evaluate(self, evaluation_input):
        raise RuntimeError("guard boom")


def _service(
    *,
    pre_llm=None,
    llm_text="The payment cap is 100.",
    guard=None,
    post=None,
    telemetry=None,
):
    post = post or _Post()
    llm = _LLM(llm_text)
    grounding_guard_executor = GroundingGuardExecutor(
        grounding_guard=guard if guard is not None else DefaultAnswerGroundingGuard(),
        grounding_mode_deriver=GroundingModeDeriver(),
        grounding_evidence_extractor=GroundingEvidenceExtractor(),
    )
    recipe = ConversationalQueryRecipe(
        pre_llm_runner=_PreLLMRunner(pre_llm),
        llm_executor=llm,
        post_llm_executor=post,
        kb_refinement_executor=None,
        grounding_guard_executor=grounding_guard_executor,
    )
    service = RecipeRequestProcessor(recipe=recipe, telemetry=telemetry or _Telemetry())
    service.llm_executor = llm
    return service, post


def _semantic_service(
    *,
    llm_text="The payment cap is 100.",
    guard=None,
    post=None,
    telemetry=None,
):
    post = post or _Post()
    llm = _LLM(llm_text)
    grounding_guard_executor = GroundingGuardExecutor(
        grounding_guard=guard if guard is not None else DefaultAnswerGroundingGuard(),
        grounding_mode_deriver=GroundingModeDeriver(),
        grounding_evidence_extractor=GroundingEvidenceExtractor(),
    )
    recipe = ConversationalSemanticCacheContinuationRecipe(
        pre_llm_runner=build_conversational_semantic_cache_pre_llm_runner(
            session_memory_store=None,
            summarization_language_model=None,
        ),
        llm_executor=llm,
        post_llm_executor=post,
        grounding_guard_executor=grounding_guard_executor,
    )
    service = RecipeRequestProcessor(recipe=recipe, telemetry=telemetry or _Telemetry())
    service.llm_executor = llm
    return service, post


@pytest.mark.asyncio
async def test_service_full_pipeline_runs_guard_before_post_llm():
    strategy = ContextStrategyTrace(is_document_scoped=True)
    tool_message = ToolMessage(
        content='{"success": true, "document_scoped": true, "document_id": "doc-1", "data": {"raw_chunks": [{"content": "The payment cap is 100.", "metadata": {"document_id": "doc-1"}}]}}',
        tool_call_id="call-1",
        name="evidence_tool",
    )
    pre_llm = PreLLMResult(
        final_messages=[HumanMessage(content="Question"), tool_message],
        mcp_context=SimpleNamespace(
            context_strategy=strategy,
            response_mode="auto",
            kb_context=None,
            _tool_stage_summary={"selected_tools": ["evidence_tool"]},
        ),
        langchain_memory=_memory(),
    )
    service, post = _service(pre_llm=pre_llm)

    bundle = await service.process_request(_request(), trace_id="trace-ground")

    assert bundle.public.context_strategy["recipe_name"] == "conversational_query"
    assert bundle.public.context_strategy["actual"]["grounding_passed"] is True
    assert bundle.public.context_strategy["actual"]["grounding_action"] == "pass"
    assert post.calls
    assert (
        post.calls[0][2].mcp_context.context_strategy.recipe_name
        == "conversational_query"
    )
    assert post.calls[0][2].mcp_context.context_strategy.actual.grounding_passed is True


@pytest.mark.asyncio
async def test_service_grounding_guard_error_fails_open_with_warning():
    strategy = ContextStrategyTrace()
    pre_llm = PreLLMResult(
        final_messages=[HumanMessage(content="Question")],
        mcp_context=SimpleNamespace(
            context_strategy=strategy,
            response_mode="auto",
            kb_context=None,
            _tool_stage_summary={},
        ),
        langchain_memory=_memory(),
    )
    telemetry = _Telemetry()
    service, _post = _service(
        pre_llm=pre_llm, guard=_FailingGuard(), telemetry=telemetry
    )

    bundle = await service.process_request(
        _request(filters={}), trace_id="trace-ground"
    )

    assert bundle.public.response
    assert any(
        w["code"] == "GROUNDING_GUARD_ERROR" for w in bundle.public.execution_warnings
    )
    assert strategy.actual.grounding_passed is None


@pytest.mark.asyncio
async def test_service_semantic_cache_path_runs_guard_with_cached_evidence():
    service, post = _semantic_service(llm_text="The payment cap is 100.")
    request = _request(
        metadata={
            "session_cache_payload": {
                "response": "Earlier answer",
                "response_mode": "auto",
                "context_strategy": ContextStrategyTrace(
                    is_document_scoped=True
                ).to_response_dict(),
                "tool_results": [
                    {
                        "tool_name": "cached_evidence",
                        "content": (
                            '{"tool_name": "document_search", "status": "success", '
                            '"summary": "Found 1 relevant document chunk.", '
                            '"chunk_count": 1, "retrieval_mode": "vector", '
                            '"data": {"success": true, "data": {"results": [{'
                            '"content": "The payment cap is 100.", '
                            '"filename": "Payment Terms.pdf", "page_number": 3, '
                            '"document_id": "doc-1", "chunk_id": "chunk-3", '
                            '"chunk_index": 3, "score": 0.9, '
                            '"metadata": {"source_id": "src-1"}}]}}}'
                        ),
                        "metadata": {"document_id": "doc-1", "document_scoped": True},
                    }
                ],
            }
        }
    )

    bundle = await service.process_request(request, trace_id="trace-ground")

    actual = bundle.public.context_strategy["actual"]
    assert (
        bundle.public.context_strategy["recipe_name"]
        == "conversational_semantic_cache_continuation"
    )
    assert actual["cache_hit"] is True
    assert actual["cache_tier"] == "semantic"
    assert actual["grounding_action"] == "pass"
    assert actual["grounding_passed"] is True
    assert post.calls[0][2].mcp_context.tool_results
    prompt_text = "\n".join(
        str(message.content) for message in service.llm_executor.calls[0]
    )
    assert "The payment cap is 100." in prompt_text
    assert "Payment Terms.pdf" in prompt_text
    assert "chunk_id" not in prompt_text
    assert "chunk_index" not in prompt_text
    assert "retrieval_mode" not in prompt_text
    assert "score" not in prompt_text


def test_exact_cache_hit_missing_guard_metadata_marks_revalidate():
    request = _request(filters={"project_id": "project-a"})
    context_strategy = cache_context_strategy(
        cache_tier="exact",
        cache_hit=True,
        base=ContextStrategyTrace().to_response_dict(),
        request=request,
        cached={},
    )

    actual = context_strategy["actual"]
    assert actual["grounding_mode"] == "document_grounded"
    assert actual["grounding_passed"] is False
    assert actual["grounding_action"] == "would_revalidate_cache"


def test_exact_cache_hit_bundle_includes_recipe_name():
    request = _request(filters={"project_id": "project-a"})

    bundle = build_exact_cache_hit_bundle(
        request=request,
        trace_id="trace-ground",
        cached={
            "response": "Cached answer",
            "response_mode": "auto",
            "tool_results": [],
            "context_strategy": ContextStrategyTrace().to_response_dict(),
        },
        cache_check_time_ms=1.0,
        recipe_name="conversational_query",
    )

    assert bundle.public.context_strategy["recipe_name"] == "conversational_query"
    assert bundle.public.context_strategy["actual"]["cache_hit"] is True


def test_exact_cache_hit_reuses_stored_guard_metadata_in_hook_payload():
    request = _request(filters={"document_id": "doc-1"})
    strategy = ContextStrategyTrace(is_document_scoped=True)
    strategy.mark_actual(
        grounding_mode="document_grounded",
        grounding_passed=True,
        grounding_action="pass",
        grounding_reason="document_grounded_evidence_present",
        guard_schema_version="grounding_guard.v1",
    )
    response = CEResponseData(
        request_id=request.request_id,
        trace_id="trace-ground",
        response="Cached answer",
        response_mode="auto",
        context_strategy=cache_context_strategy(
            cache_tier="exact",
            cache_hit=True,
            base=strategy.to_response_dict(),
            request=request,
            cached={"context_strategy": strategy.to_response_dict()},
        ),
    )
    payload = build_exact_cache_hit_hook_payload(
        request=request,
        trace_id="trace-ground",
        tier="exact",
        cached={"context_strategy": strategy.to_response_dict()},
        response=response,
    )

    assert payload["grounding_guard_result"]["grounding_passed"] is True
    assert payload["grounding_guard_result"]["grounding_action"] == "pass"
