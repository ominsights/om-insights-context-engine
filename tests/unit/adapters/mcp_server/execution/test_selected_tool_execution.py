import json
import time
from types import SimpleNamespace

import pytest

from context_engine.evidence.models import EvidencePlan
from context_engine.models.context_strategy import ContextStrategyTrace
from tests.unit.adapters.mcp_server._support import (
    _client_for_preparation_tests,
    _EchoToolExecutor,
    _RecordingToolExecutor,
)


@pytest.mark.asyncio
async def test_selected_evidence_provider_is_blocked_without_concrete_scope():
    client = _client_for_preparation_tests()
    client.tool_execution_timeout_seconds = 5.0
    client.tool_executor = _RecordingToolExecutor()
    tool = SimpleNamespace(
        name="document_search",
        metadata={
            "mcp_tool": {
                "category": "search",
                "side_effect": "read",
                "provides": ["evidence_chunks"],
                "input_schema": {"properties": {"query": {}, "document_ids": {}}},
            }
        },
    )
    strategy = ContextStrategyTrace()
    mcp_context = SimpleNamespace(
        request=SimpleNamespace(
            query="written statement not filed and ex parte evidence marked before judgment",
            filters={},
            metadata={},
            user_id="user-123",
            idempotency_key=None,
        ),
        context_strategy=strategy,
        memory={
            "active_focus": {
                "focus_type": "document",
                "document_filename": "Label Only.pdf",
            }
        },
        session_id="sess-123",
        conversation_id="conv-123",
        langchain_config=None,
    )

    results, executed, warnings = await client.execution._execute_selected_tools(
        tool_calls=[
            {
                "name": "document_search",
                "args": {"query": "general legal procedure"},
                "id": "call-1",
            }
        ],
        tools=[tool],
        mcp_context=mcp_context,
        business_id="biz-123",
        deadline=time.monotonic() + 10,
    )

    assert client.tool_executor.calls == []
    assert executed[0]["name"] == "document_search"
    assert [warning["code"] for warning in warnings] == ["EVIDENCE_SCOPE_REQUIRED"]
    assert strategy.actual.blocked_tools == ["document_search"]
    assert strategy.actual.blocked_tool_reasons == [
        {"tool": "document_search", "reason": "missing_evidence_scope"}
    ]
    payload = json.loads(results[0].content)
    assert payload["error_code"] == "EVIDENCE_SCOPE_REQUIRED"
    assert payload["missing_artifacts"] == ["missing_evidence_scope"]


@pytest.mark.asyncio
async def test_execute_selected_tools_skips_when_deadline_is_exhausted():
    client = _client_for_preparation_tests()
    client.tool_execution_timeout_seconds = 5.0
    client.tool_executor = _RecordingToolExecutor()

    results, executed, warnings = await client.execution._execute_selected_tools(
        tool_calls=[
            {"name": "search_tool", "args": {"query": "lease"}, "id": "call-1"}
        ],
        tools=[SimpleNamespace(name="search_tool", metadata={"mcp_tool": {}})],
        mcp_context=SimpleNamespace(
            request=SimpleNamespace(user_id="user-123", idempotency_key=None),
            session_id="sess-123",
            conversation_id="conv-123",
            langchain_config=None,
        ),
        business_id="biz-123",
        deadline=time.monotonic() + 0.1,
    )

    assert results == []
    assert executed == [
        {"name": "search_tool", "args": {"query": "lease"}, "id": "call-1"}
    ]
    assert [warning["code"] for warning in warnings] == ["TOOL_EXECUTION_SKIPPED"]
    assert client.tool_executor.calls == []


@pytest.mark.asyncio
async def test_execute_selected_tools_blocks_missing_required_artifact():
    client = _client_for_preparation_tests()
    client.tool_execution_timeout_seconds = 5.0
    client.tool_executor = _RecordingToolExecutor()
    tool = SimpleNamespace(
        name="consumer_tool",
        metadata={
            "mcp_tool": {
                "requires": ["evidence_chunks"],
                "input_schema": {"properties": {"query": {}}},
            }
        },
    )

    results, executed, warnings = await client.execution._execute_selected_tools(
        tool_calls=[
            {"name": "consumer_tool", "args": {"query": "summarize"}, "id": "call-1"}
        ],
        tools=[tool],
        mcp_context=SimpleNamespace(
            request=SimpleNamespace(
                user_id="user-123",
                idempotency_key=None,
                filters={"document_id": "doc-123"},
            ),
            context_strategy=ContextStrategyTrace(),
            session_id="sess-123",
            conversation_id="conv-123",
            langchain_config=None,
        ),
        business_id="biz-123",
        deadline=time.monotonic() + 10,
    )

    assert executed[0]["name"] == "consumer_tool"
    assert client.tool_executor.calls == []
    assert [warning["code"] for warning in warnings] == [
        "AUTO_MATERIALIZATION_NO_PROVIDER",
        "TOOL_REQUIRED_ARTIFACT_MISSING",
    ]
    payload = json.loads(results[0].content)
    assert payload["error_code"] == "TOOL_REQUIRED_ARTIFACT_MISSING"
    assert payload["missing_artifacts"] == ["evidence_chunks"]


@pytest.mark.asyncio
async def test_execute_selected_tools_uses_evidence_plan_block_reason_for_required_evidence():
    client = _client_for_preparation_tests()
    client.tool_execution_timeout_seconds = 5.0
    client.tool_executor = _RecordingToolExecutor()
    tool = SimpleNamespace(
        name="consumer_tool",
        metadata={
            "mcp_tool": {
                "requires": ["evidence_chunks"],
                "input_schema": {"properties": {"query": {}}},
            }
        },
    )

    results, executed, warnings = await client.execution._execute_selected_tools(
        tool_calls=[
            {"name": "consumer_tool", "args": {"query": "summarize"}, "id": "call-1"}
        ],
        tools=[tool],
        mcp_context=SimpleNamespace(
            request=SimpleNamespace(
                user_id="user-123", idempotency_key=None, filters={}
            ),
            context_strategy=ContextStrategyTrace(),
            evidence_plan=EvidencePlan(
                status="scope_required", planning_mode="deterministic_contract"
            ),
            session_id="sess-123",
            conversation_id="conv-123",
            langchain_config=None,
        ),
        business_id="biz-123",
        deadline=time.monotonic() + 10,
    )

    assert executed[0]["name"] == "consumer_tool"
    assert client.tool_executor.calls == []
    assert [warning["code"] for warning in warnings] == ["SCOPE_REQUIRED"]
    payload = json.loads(results[0].content)
    assert payload["error_code"] == "SCOPE_REQUIRED"
    assert payload["missing_artifacts"] == ["evidence_chunks"]


@pytest.mark.asyncio
async def test_execute_selected_tools_falls_back_when_optional_artifact_graph_cycles():
    client = _client_for_preparation_tests()
    client.tool_execution_timeout_seconds = 5.0
    client.tool_executor = _EchoToolExecutor()
    tools = [
        SimpleNamespace(
            name="tool_a", metadata={"mcp_tool": {"provides": ["artifact_a"]}}
        ),
        SimpleNamespace(
            name="tool_b", metadata={"mcp_tool": {"provides": ["artifact_b"]}}
        ),
    ]
    tool_calls = [
        {
            "name": "tool_a",
            "args": {"query": "a"},
            "id": "call-a",
            "_optional_materialized_artifacts": ["artifact_b"],
        },
        {
            "name": "tool_b",
            "args": {"query": "b"},
            "id": "call-b",
            "_optional_materialized_artifacts": ["artifact_a"],
        },
    ]

    results, executed, warnings = await client.execution._execute_selected_tools(
        tool_calls=tool_calls,
        tools=tools,
        mcp_context=SimpleNamespace(
            request=SimpleNamespace(user_id="user-123", idempotency_key=None),
            context_strategy=ContextStrategyTrace(),
            session_id="sess-123",
            conversation_id="conv-123",
            langchain_config=None,
        ),
        business_id="biz-123",
        deadline=time.monotonic() + 10,
    )

    assert [warning["code"] for warning in warnings] == ["TOOL_ARTIFACT_GRAPH_CYCLE"]
    assert [message.name for message in results] == ["tool_a", "tool_b"]
    assert [call["name"] for call in executed] == ["tool_a", "tool_b"]
    assert len(client.tool_executor.calls) == 1
