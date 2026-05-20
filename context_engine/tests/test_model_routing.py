from types import SimpleNamespace

import pytest
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from context_engine.models.context_strategy import ContextStrategyTrace
from context_engine.models.execution_policy import ExecutionPolicy
from context_engine.llm.local_deterministic import LocalDeterministicChatModel
from context_engine.pipeline.executors.llm.default_llm_executor import (
    DefaultLLMExecutor,
)
from context_engine.pipeline.executors.llm.model_selector import DefaultModelSelector


class _FakeModel:
    def __init__(self, name):
        self.name = name
        self.bound = {}

    def bind(self, **kwargs):
        clone = _FakeModel(self.name)
        clone.bound = dict(kwargs)
        return clone

    def invoke(self, _messages, config=None):
        return SimpleNamespace(
            content=f"{self.name}:{self.bound.get('max_tokens', 'default')}",
            usage_metadata={"input_tokens": 1, "output_tokens": 2, "total_tokens": 3},
        )


class _Tracker:
    def __init__(self):
        self.metadata = {}

    def start_stage(self, _stage):
        pass

    def end_stage(self, stage, status="complete", metadata=None):
        self.metadata[stage] = metadata or {}

    def record_metric(self, key, value):
        self.metadata[key] = value


@pytest.mark.asyncio
async def test_llm_executor_routes_by_policy_and_records_selection():
    selector = DefaultModelSelector(
        default_model=_FakeModel("standard"),
        fast_model=_FakeModel("fast"),
        strong_model=_FakeModel("strong"),
        default_timeout_seconds=45,
        tier_timeouts={"fast": 10, "standard": 45, "strong": 60},
        model_labels={
            "fast": "gpt-fast",
            "standard": "gpt-standard",
            "strong": "gpt-strong",
        },
    )
    phase = DefaultLLMExecutor(
        llm_model=_FakeModel("standard"), timeout_seconds=45, model_selector=selector
    )
    strategy = ContextStrategyTrace()
    context = SimpleNamespace(
        policy=ExecutionPolicy(llm_tier="fast", max_response_tokens=321),
        context_strategy=strategy,
        langchain_config=None,
    )
    tracker = _Tracker()

    result = await phase.execute([HumanMessage(content="hello")], context, tracker)

    assert result.response_text == "fast:321"
    assert strategy.actual.llm_tier == "fast"
    assert strategy.actual.llm_model_label == "gpt-fast"
    assert strategy.actual.llm_timeout_seconds == 10
    assert tracker.metadata["llm_invocation"]["llm_model_label"] == "gpt-fast"


@pytest.mark.asyncio
async def test_local_deterministic_model_selects_document_search_without_vendor_key():
    model = LocalDeterministicChatModel()
    tool = SimpleNamespace(
        name="document_search",
        metadata={"mcp_tool": {"category": "search", "provides": ["evidence_chunks"]}},
    )

    result = await model.bind_tools([tool]).ainvoke(
        [HumanMessage(content="Find the payment clause in my uploaded document")]
    )

    assert result.tool_calls[0]["name"] == "document_search"


@pytest.mark.asyncio
async def test_local_deterministic_model_uses_scope_hint_and_tool_metadata():
    model = LocalDeterministicChatModel()
    tool = SimpleNamespace(
        name="workspace_retriever",
        metadata={"mcp_tool": {"category": "retrieval", "provides": ["evidence_chunks"]}},
    )

    result = await model.bind_tools([tool]).ainvoke(
        [
            SystemMessage(content="Trusted evidence scope present: fields=document_ids; document_count=1"),
            HumanMessage(content="What are the key dates?"),
        ]
    )

    assert result.tool_calls[0]["name"] == "workspace_retriever"


@pytest.mark.asyncio
async def test_local_deterministic_model_returns_refinement_json_for_context_plan_prompt():
    model = LocalDeterministicChatModel()

    result = await model.ainvoke(
        [
            SystemMessage(
                content='Return valid JSON only. JSON schema: {"effective_query": "", "confidence": 0.0, "layout_hint": "standard"}'
            ),
            HumanMessage(
                content="Refine this query:\nTell me more about that last point."
            ),
        ]
    )

    assert '"effective_query"' in result.content
    assert '"confidence"' in result.content


@pytest.mark.asyncio
async def test_local_deterministic_model_does_not_echo_raw_tool_evidence():
    model = LocalDeterministicChatModel()

    result = await model.ainvoke(
        [
            HumanMessage(content="What are the payment terms?"),
            ToolMessage(
                content='{"results": [{"content": "Payment is due in 60 days."}]}',
                tool_call_id="call_1",
            ),
        ]
    )

    assert "relevant source material" in result.content
    assert "60 days" not in result.content
    assert '{"results"' not in result.content
