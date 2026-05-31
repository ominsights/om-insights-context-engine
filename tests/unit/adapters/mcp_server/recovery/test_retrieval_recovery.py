import json
import time
from types import SimpleNamespace

import pytest

from tests.unit.adapters.mcp_server._support import (
    _AlternativeQueryLLM,
    _client_for_preparation_tests,
    _FailingAlternativeQueryLLM,
    _RecoveryToolExecutor,
    _RecordingToolExecutor,
)


@pytest.mark.asyncio
async def test_retrieval_recovery_executes_alternative_queries_after_empty_original_fallback():
    client = _client_for_preparation_tests()
    client.tool_execution_timeout_seconds = 5.0
    client.recovery_generation_timeout_seconds = 5.0
    client.language_model_client = _AlternativeQueryLLM()
    client.tool_executor = _RecoveryToolExecutor()
    tool = SimpleNamespace(
        name="document_search",
        metadata={
            "mcp_tool": {
                "category": "search",
                "side_effect": "read",
                "input_schema": {"properties": {"query": {}}},
            }
        },
    )
    mcp_context = SimpleNamespace(
        request=SimpleNamespace(user_id="user-123", idempotency_key=None, domain="all"),
        session_id="sess-123",
        conversation_id="conv-123",
        langchain_config=None,
    )

    results, calls, warnings = await client.recovery._attempt_retrieval_recovery(
        original_query="payment terms",
        tools=[tool],
        mcp_context=mcp_context,
        called_tool_names={"analysis_tool"},
        business_id="biz-123",
        request_filters={},
        deadline=time.monotonic() + 10,
        retrieval_tool_name="document_search",
    )

    assert [warning["code"] for warning in warnings] == ["RETRIEVAL_RECOVERY_USED"]
    assert (
        json.loads(results[0].content)["data"]["answer"] == "Alternative evidence found"
    )
    assert calls[0]["args"]["query"] == "alternative payment terms"
    assert len(client.tool_executor.calls) == 2


@pytest.mark.asyncio
async def test_retrieval_recovery_skips_when_remaining_budget_is_too_small():
    client = _client_for_preparation_tests()
    client.retrieval_tool_categories = {"search"}
    client.min_recovery_budget_seconds = 5.0
    client.tool_executor = _RecordingToolExecutor()
    tool = SimpleNamespace(
        name="document_search",
        metadata={
            "mcp_tool": {
                "category": "search",
                "side_effect": "read",
                "input_schema": {"properties": {"query": {}}},
            }
        },
    )
    mcp_context = SimpleNamespace(
        request=SimpleNamespace(user_id="user-123", idempotency_key=None, domain="all"),
        context_strategy=SimpleNamespace(query_type="retrieval"),
        session_id="sess-123",
        conversation_id="conv-123",
        langchain_config=None,
    )

    results, calls, warnings = await client.recovery.maybe_recover_retrieval(
        query="what are the payment terms in the document?",
        tool_result_messages=[],
        tool_calls=[],
        tools=[tool],
        mcp_context=mcp_context,
        business_id="biz-123",
        request_filters={},
        active_tools=None,
        generic_help_query=False,
        deadline=time.monotonic() + 0.1,
    )

    assert results == []
    assert calls == []
    assert [warning["code"] for warning in warnings] == ["RETRIEVAL_RECOVERY_SKIPPED"]
    assert client.tool_executor.calls == []


@pytest.mark.asyncio
async def test_retrieval_recovery_reports_alternative_generation_failure():
    client = _client_for_preparation_tests()
    client.recovery_generation_timeout_seconds = 5.0
    client.language_model_client = _FailingAlternativeQueryLLM()
    client.tool_executor = _RecordingToolExecutor()
    tool = SimpleNamespace(
        name="document_search",
        metadata={
            "mcp_tool": {
                "category": "search",
                "side_effect": "read",
                "input_schema": {"properties": {"query": {}}},
            }
        },
    )
    mcp_context = SimpleNamespace(
        request=SimpleNamespace(user_id="user-123", idempotency_key=None, domain="all"),
        session_id="sess-123",
        conversation_id="conv-123",
        langchain_config=None,
    )

    results, calls, warnings = await client.recovery._attempt_retrieval_recovery(
        original_query="payment terms",
        tools=[tool],
        mcp_context=mcp_context,
        called_tool_names={"document_search"},
        business_id="biz-123",
        request_filters={},
        deadline=time.monotonic() + 10,
        retrieval_tool_name="document_search",
    )

    assert results == []
    assert calls == []
    assert [warning["code"] for warning in warnings] == ["RETRIEVAL_RECOVERY_FAILED"]
    assert client.tool_executor.calls == []


@pytest.mark.asyncio
async def test_retrieval_recovery_skips_alternative_generation_when_deadline_is_exhausted():
    client = _client_for_preparation_tests()
    client.recovery_generation_timeout_seconds = 5.0
    client.tool_executor = _RecordingToolExecutor()
    tool = SimpleNamespace(
        name="document_search",
        metadata={
            "mcp_tool": {
                "category": "search",
                "side_effect": "read",
                "input_schema": {"properties": {"query": {}}},
            }
        },
    )
    mcp_context = SimpleNamespace(
        request=SimpleNamespace(user_id="user-123", idempotency_key=None, domain="all"),
        session_id="sess-123",
        conversation_id="conv-123",
        langchain_config=None,
    )

    results, calls, warnings = await client.recovery._attempt_retrieval_recovery(
        original_query="payment terms",
        tools=[tool],
        mcp_context=mcp_context,
        called_tool_names={"document_search"},
        business_id="biz-123",
        request_filters={},
        deadline=time.monotonic() + 0.1,
        retrieval_tool_name="document_search",
    )

    assert results == []
    assert calls == []
    assert [warning["code"] for warning in warnings] == ["RETRIEVAL_RECOVERY_SKIPPED"]
    assert client.tool_executor.calls == []
