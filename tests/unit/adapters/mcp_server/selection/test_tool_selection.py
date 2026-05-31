import time
from types import SimpleNamespace

import pytest

from context_engine.adapters.mcp_server.selection.selection import ToolSelection
from context_engine.models.context_strategy import ContextStrategyTrace
from tests.unit.adapters.mcp_server._support import (
    _client_for_preparation_tests,
    _FailingToolSelector,
    _ReturningToolSelector,
    _SlowToolSelector,
)


def test_select_explicit_tools_accepts_name_slug_and_reports_invalid_identifier():
    client = _client_for_preparation_tests()
    tool = SimpleNamespace(
        name="Risk Review Tool",
        metadata={"mcp_tool": {"slug": "custom_biz_risk_review_tool"}},
    )

    selection_message, tool_calls, warnings = client.selection._select_explicit_tools(
        query="review this risk",
        active_tools=[
            "custom_biz_risk_review_tool",
            "Risk Review Tool",
            "missing_tool",
        ],
        tools=[tool],
        business_id="biz-123",
    )

    assert selection_message is None
    assert [call["name"] for call in tool_calls] == ["Risk Review Tool"]
    assert tool_calls[0]["args"] == {"query": "review this risk"}
    assert [warning["code"] for warning in warnings] == ["INVALID_ACTIVE_TOOLS"]


@pytest.mark.asyncio
async def test_select_tools_uses_llm_selector_for_scoped_fact_lookup():
    client = _client_for_preparation_tests()
    client.retrieval_tool_categories = {"search"}
    client.tool_selector = _ReturningToolSelector(
        [
            {
                "name": "document_search",
                "args": {"query": "payment terms"},
                "id": "selector-1",
            }
        ]
    )
    client.tool_selection_timeout_seconds = 1.0
    tool = SimpleNamespace(
        name="document_search",
        metadata={
            "mcp_tool": {
                "category": "search",
                "side_effect": "read",
                "provides": ["evidence_chunks"],
                "contract_role": "evidence_provider",
                "input_schema": {"properties": {"query": {}, "document_ids": {}}},
            }
        },
    )
    mcp_context = SimpleNamespace(
        history=[],
        summary_memory="",
        langchain_config=None,
        session_id="session-1",
        conversation_id="conversation-1",
        request=SimpleNamespace(filters={"document_ids": ["doc-1"]}),
        memory={},
    )

    _, tool_calls, warnings = await client.selection._select_tools_with_llm(
        query="What are the payment terms in the vendor agreement?",
        tools=[tool],
        mcp_context=mcp_context,
        request=mcp_context.request,
        business_id="biz-123",
        domain="legal",
        deadline=time.monotonic() + 10,
        context_strategy=ContextStrategyTrace(query_type="factual"),
    )

    assert warnings == []
    assert [call["name"] for call in tool_calls] == ["document_search"]
    assert tool_calls[0]["id"] == "selector-1"
    assert tool_calls[0]["args"]["query"] == "payment terms"


@pytest.mark.asyncio
async def test_select_tools_timeout_does_not_bypass_selector_with_keyword_routing():
    client = _client_for_preparation_tests()
    client.retrieval_tool_categories = {"search"}
    client.tool_selector = _SlowToolSelector()
    client.tool_selection_timeout_seconds = 0.01
    tool = SimpleNamespace(
        name="document_search",
        metadata={
            "mcp_tool": {
                "category": "search",
                "side_effect": "read",
                "input_schema": {"properties": {"query": {}, "document_ids": {}}},
            }
        },
    )
    mcp_context = SimpleNamespace(
        history=[],
        summary_memory="",
        langchain_config=None,
        session_id="session-1",
        conversation_id="conversation-1",
        request=SimpleNamespace(filters={"document_ids": ["doc-1"]}),
        memory={},
    )

    _, tool_calls, warnings = await client.selection._select_tools_with_llm(
        query="What are the payment terms in the vendor agreement?",
        tools=[tool],
        mcp_context=mcp_context,
        request=mcp_context.request,
        business_id="biz-123",
        domain="legal",
        deadline=time.monotonic() + 10,
        context_strategy=ContextStrategyTrace(query_type="factual"),
    )

    assert tool_calls == []
    assert [warning["code"] for warning in warnings] == ["TOOL_SELECTION_TIMEOUT"]


def test_preferred_categories_are_scope_aware_and_include_research():
    client = _client_for_preparation_tests()

    assert client.selection._preferred_categories_for_strategy(
        ContextStrategyTrace(query_type="factual")
    ) == ["research", "lookup", "analysis", "retrieval", "search", "extraction"]
    assert client.selection._preferred_categories_for_strategy(
        ContextStrategyTrace(query_type="factual", is_document_scoped=True),
        request=SimpleNamespace(filters={"document_id": "doc-1"}),
    ) == ["retrieval", "search", "lookup", "analysis", "extraction", "research"]
    assert client.selection._preferred_categories_for_strategy(
        ContextStrategyTrace(query_type="factual", is_document_scoped=True),
        request=SimpleNamespace(filters={}),
    ) == ["research", "lookup", "analysis", "retrieval", "search", "extraction"]
    assert client.selection._preferred_categories_for_strategy(
        ContextStrategyTrace(query_type="analytical")
    ) == ["analysis", "research", "lookup", "retrieval", "search", "extraction"]
    assert client.selection._preferred_categories_for_strategy(
        ContextStrategyTrace(query_type="analytical", is_document_scoped=True),
        request=SimpleNamespace(filters={"project_id": "project-1"}),
    ) == ["analysis", "extraction", "retrieval", "search", "research", "lookup"]
    assert client.selection._preferred_categories_for_strategy(
        ContextStrategyTrace(query_type="generative")
    ) == [
        "generation",
        "research",
        "analysis",
        "lookup",
        "retrieval",
        "search",
        "extraction",
    ]


def test_tool_category_ranking_prefers_research_before_document_retrieval_when_unscoped():
    client = _client_for_preparation_tests()
    tools = [
        SimpleNamespace(
            name="document_search", metadata={"mcp_tool": {"category": "retrieval"}}
        ),
        SimpleNamespace(
            name="order_extraction", metadata={"mcp_tool": {"category": "extraction"}}
        ),
        SimpleNamespace(
            name="risk_analyzer", metadata={"mcp_tool": {"category": "analysis"}}
        ),
        SimpleNamespace(
            name="precedent_research", metadata={"mcp_tool": {"category": "research"}}
        ),
    ]
    preferred = client.selection._preferred_categories_for_strategy(
        ContextStrategyTrace(query_type="factual")
    )

    ranked = client.selection._rank_tools_for_strategy(tools, preferred)

    assert [tool.name for tool in ranked] == [
        "precedent_research",
        "risk_analyzer",
        "document_search",
        "order_extraction",
    ]


def test_tool_category_ranking_prefers_document_retrieval_when_scope_is_concrete():
    client = _client_for_preparation_tests()
    tools = [
        SimpleNamespace(
            name="precedent_research", metadata={"mcp_tool": {"category": "research"}}
        ),
        SimpleNamespace(
            name="risk_analyzer", metadata={"mcp_tool": {"category": "analysis"}}
        ),
        SimpleNamespace(
            name="document_search", metadata={"mcp_tool": {"category": "retrieval"}}
        ),
        SimpleNamespace(
            name="order_extraction", metadata={"mcp_tool": {"category": "extraction"}}
        ),
    ]
    preferred = client.selection._preferred_categories_for_strategy(
        ContextStrategyTrace(query_type="factual", is_document_scoped=True),
        request=SimpleNamespace(filters={"document_id": "doc-1"}),
    )

    ranked = client.selection._rank_tools_for_strategy(tools, preferred)

    assert [tool.name for tool in ranked] == [
        "document_search",
        "risk_analyzer",
        "order_extraction",
        "precedent_research",
    ]


@pytest.mark.asyncio
async def test_select_tool_calls_skips_conversational_queries_without_llm_selection():
    client = _client_for_preparation_tests()

    (
        selection_message,
        tool_calls,
        generic_help_query,
        warnings,
    ) = await client.selection._select_tool_calls(
        query="Say hello in one short sentence.",
        tools=[SimpleNamespace(name="document_search")],
        mcp_context=SimpleNamespace(),
        request=SimpleNamespace(),
        business_id="biz-123",
        domain="all",
        active_tools=None,
        deadline=999999999.0,
        context_strategy=SimpleNamespace(query_type="conversational"),
    )

    assert selection_message is None
    assert tool_calls == []
    assert generic_help_query is False
    assert warnings == []


@pytest.mark.asyncio
async def test_select_tools_with_llm_reports_when_no_auto_selectable_tools_are_available():
    client = _client_for_preparation_tests()
    tool = SimpleNamespace(
        name="manual_only_tool",
        metadata={"mcp_tool": {"selection_visibility": "explicit_only"}},
    )

    (
        selection_message,
        tool_calls,
        warnings,
    ) = await client.selection._select_tools_with_llm(
        query="analyze this",
        tools=[tool],
        mcp_context=SimpleNamespace(
            history=[],
            summary_memory="",
            langchain_config=None,
            session_id="sess-123",
            conversation_id="conv-123",
        ),
        request=SimpleNamespace(document_filenames=[]),
        business_id="biz-123",
        domain="all",
        deadline=time.monotonic() + 10,
        context_strategy=SimpleNamespace(query_type="analytical"),
    )

    assert selection_message is None
    assert tool_calls == []
    assert [warning["code"] for warning in warnings] == ["NO_SYSTEM_TOOLS_AVAILABLE"]


@pytest.mark.asyncio
async def test_select_tools_with_llm_skips_when_deadline_is_exhausted():
    client = _client_for_preparation_tests()
    client.tool_selection_timeout_seconds = 5.0
    client.tool_selector = _SlowToolSelector()
    tool = SimpleNamespace(
        name="search_tool",
        metadata={"mcp_tool": {"selection_visibility": "auto_selectable"}},
    )

    (
        selection_message,
        tool_calls,
        warnings,
    ) = await client.selection._select_tools_with_llm(
        query="analyze this",
        tools=[tool],
        mcp_context=SimpleNamespace(
            history=[],
            summary_memory="",
            langchain_config=None,
            session_id="sess-123",
            conversation_id="conv-123",
        ),
        request=SimpleNamespace(document_filenames=[]),
        business_id="biz-123",
        domain="all",
        deadline=time.monotonic() + 0.1,
        context_strategy=SimpleNamespace(query_type="analytical"),
    )

    assert selection_message is None
    assert tool_calls == []
    assert [warning["code"] for warning in warnings] == ["TOOL_SELECTION_SKIPPED"]


@pytest.mark.asyncio
async def test_select_tools_with_llm_reports_selector_timeout():
    client = _client_for_preparation_tests()
    client.tool_selection_timeout_seconds = 0.01
    client.tool_selector = _SlowToolSelector()
    tool = SimpleNamespace(
        name="search_tool",
        metadata={"mcp_tool": {"selection_visibility": "auto_selectable"}},
    )

    (
        selection_message,
        tool_calls,
        warnings,
    ) = await client.selection._select_tools_with_llm(
        query="analyze this",
        tools=[tool],
        mcp_context=SimpleNamespace(
            history=[],
            summary_memory="",
            langchain_config=None,
            session_id="sess-123",
            conversation_id="conv-123",
        ),
        request=SimpleNamespace(document_filenames=[]),
        business_id="biz-123",
        domain="all",
        deadline=time.monotonic() + 10,
        context_strategy=SimpleNamespace(query_type="analytical"),
    )

    assert selection_message is None
    assert tool_calls == []
    assert [warning["code"] for warning in warnings] == ["TOOL_SELECTION_TIMEOUT"]


@pytest.mark.asyncio
async def test_select_tools_with_llm_reports_selector_exception():
    client = _client_for_preparation_tests()
    client.tool_selection_timeout_seconds = 5.0
    client.tool_selector = _FailingToolSelector()
    tool = SimpleNamespace(
        name="search_tool",
        metadata={"mcp_tool": {"selection_visibility": "auto_selectable"}},
    )

    (
        selection_message,
        tool_calls,
        warnings,
    ) = await client.selection._select_tools_with_llm(
        query="analyze this",
        tools=[tool],
        mcp_context=SimpleNamespace(
            history=[],
            summary_memory="",
            langchain_config=None,
            session_id="sess-123",
            conversation_id="conv-123",
        ),
        request=SimpleNamespace(document_filenames=[]),
        business_id="biz-123",
        domain="all",
        deadline=time.monotonic() + 10,
        context_strategy=SimpleNamespace(query_type="analytical"),
    )

    assert selection_message is None
    assert tool_calls == []
    assert [warning["code"] for warning in warnings] == ["TOOL_SELECTION_FAILED"]


def test_retrieval_fallback_does_not_treat_generic_help_as_document_grounded():
    assert ToolSelection._is_capability_help_query("hello, what can you do?")
    assert not ToolSelection._looks_document_grounded_query(
        "hello, what can you do?", "comparative"
    )


def test_retrieval_fallback_does_not_treat_general_comparison_as_document_grounded():
    query = "what is the difference between an llc and a partnership?"

    assert not ToolSelection._looks_document_grounded_query(query, "comparative")


def test_retrieval_fallback_keeps_document_comparison_coverage():
    query = "compare the payment terms across my uploaded contracts"

    assert ToolSelection._looks_document_grounded_query(query, "comparative")


def test_retrieval_fallback_does_not_treat_legal_procedure_words_as_document_scope():
    query = "written statement not filed and ex parte evidence marked before judgment"

    assert not ToolSelection._looks_document_grounded_query(query, "analytical")
