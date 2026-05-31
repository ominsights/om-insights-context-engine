import json
from types import SimpleNamespace


from context_engine.adapters.mcp_server.selection.selection import ToolSelection
from context_engine.models.context_strategy import ContextStrategyTrace
from tests.unit.adapters.mcp_server._support import (
    _client_for_preparation_tests,
)


def test_prepare_tool_calls_caps_before_injecting_document_and_project_filters():
    client = _client_for_preparation_tests()
    tools = [
        SimpleNamespace(
            name="document_search",
            metadata={
                "mcp_tool": {
                    "category": "search",
                    "side_effect": "read",
                    "input_schema": {
                        "properties": {"query": {}, "document_id": {}, "project_id": {}}
                    },
                }
            },
        ),
        SimpleNamespace(
            name="risk_review",
            metadata={
                "mcp_tool": {
                    "category": "analysis",
                    "side_effect": "read",
                    "input_schema": {"properties": {}},
                }
            },
        ),
    ]
    tool_by_name = {tool.name: tool for tool in tools}
    tool_calls = [
        {"name": "document_search", "args": {"query": "lease"}, "id": "call-1"},
        {"name": "risk_review", "args": {"query": "lease"}, "id": "call-2"},
    ]
    policy = SimpleNamespace(max_tool_calls=1)
    mcp_context = SimpleNamespace(context_strategy=None)

    prepared, warnings = client.preparation._prepare_tool_calls(
        query="lease",
        tool_calls=tool_calls,
        tools=tools,
        tool_by_name=tool_by_name,
        active_tools=None,
        request_filters={"document_id": "doc-123", "project_id": "project-456"},
        policy=policy,
        context_strategy=None,
        mcp_context=mcp_context,
        business_id="biz-123",
    )

    assert warnings == []
    assert len(prepared) == 1
    assert prepared[0]["name"] == "document_search"
    assert prepared[0]["args"]["document_id"] == "doc-123"
    assert prepared[0]["args"]["project_id"] == "project-456"


def test_prepare_tool_calls_inserts_retrieval_for_empty_selection_with_project_scope():
    client = _client_for_preparation_tests()
    client.retrieval_tool_categories = {"search"}
    tool = SimpleNamespace(
        name="document_search",
        metadata={
            "mcp_tool": {
                "category": "search",
                "side_effect": "read",
                "input_schema": {"properties": {"query": {}, "project_id": {}}},
            }
        },
    )
    mcp_context = SimpleNamespace(
        context_strategy=ContextStrategyTrace(query_type="analytical"),
        request=SimpleNamespace(filters={"project_id": "project-456"}),
        memory={},
    )

    prepared, warnings = client.preparation._prepare_tool_calls(
        query="Which matters have due dates in June?",
        tool_calls=[],
        tools=[tool],
        tool_by_name={tool.name: tool},
        active_tools=None,
        request_filters={"project_id": "project-456"},
        policy=None,
        context_strategy=mcp_context.context_strategy,
        mcp_context=mcp_context,
        business_id="biz-123",
    )

    assert [call["name"] for call in prepared] == ["document_search"]
    assert prepared[0]["args"]["project_id"] == "project-456"
    assert warnings[0]["code"] == "TOOL_SELECTION_FALLBACK"


def test_prepare_tool_calls_inserts_retrieval_for_empty_selection_with_document_scope():
    client = _client_for_preparation_tests()
    client.retrieval_tool_categories = {"search"}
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
        context_strategy=ContextStrategyTrace(query_type="factual"),
        request=SimpleNamespace(filters={"document_ids": ["doc-1"]}),
        memory={},
    )

    prepared, warnings = client.preparation._prepare_tool_calls(
        query="What are the filing dates for the selected record?",
        tool_calls=[],
        tools=[tool],
        tool_by_name={tool.name: tool},
        active_tools=None,
        request_filters={"document_ids": ["doc-1"]},
        policy=None,
        context_strategy=mcp_context.context_strategy,
        mcp_context=mcp_context,
        business_id="biz-123",
    )

    assert [call["name"] for call in prepared] == ["document_search"]
    assert prepared[0]["args"]["document_ids"] == ["doc-1"]
    assert warnings[0]["code"] == "TOOL_SELECTION_FALLBACK"


def test_prepare_tool_calls_keeps_generic_retrieval_fallback_for_explicit_document_intent():
    client = _client_for_preparation_tests()
    client.retrieval_tool_categories = {"search"}
    tool = SimpleNamespace(
        name="document_search",
        metadata={
            "mcp_tool": {
                "category": "search",
                "side_effect": "read",
                "input_schema": {"properties": {"query": {}, "project_id": {}}},
            }
        },
    )
    mcp_context = SimpleNamespace(
        context_strategy=ContextStrategyTrace(query_type="analytical"),
        request=SimpleNamespace(filters={"project_id": "project-456"}),
        memory={},
    )

    prepared, warnings = client.preparation._prepare_tool_calls(
        query="Compare the due dates across my uploaded documents",
        tool_calls=[],
        tools=[tool],
        tool_by_name={tool.name: tool},
        active_tools=None,
        request_filters={"project_id": "project-456"},
        policy=None,
        context_strategy=mcp_context.context_strategy,
        mcp_context=mcp_context,
        business_id="biz-123",
    )

    assert [call["name"] for call in prepared] == ["document_search"]
    assert prepared[0]["args"]["project_id"] == "project-456"
    assert warnings[0]["code"] == "TOOL_SELECTION_FALLBACK"


def test_tool_selection_hint_includes_trusted_scope_without_raw_ids():
    hint = ToolSelection._tool_selection_hint(
        ContextStrategyTrace(query_type="factual"),
        ["retrieval"],
        evidence_scope_hint=ToolSelection._evidence_scope_hint(
            SimpleNamespace(
                filters={"document_ids": ["doc-1", "doc-2"], "project_id": "project-1"}
            )
        ),
    )

    assert hint["evidence_scope"] == {
        "has_scope": True,
        "scope_fields": ["document_ids", "project_id"],
        "document_count": 2,
        "has_project_scope": True,
    }
    assert hint["needs_cross_session"] is False
    assert "doc-1" not in json.dumps(hint)


def test_prepare_tool_calls_does_not_compose_vertical_tools_from_query_keywords():
    client = _client_for_preparation_tests()
    client.retrieval_tool_categories = {"search"}
    tools = [
        SimpleNamespace(
            name="document_search",
            metadata={
                "mcp_tool": {
                    "category": "search",
                    "side_effect": "read",
                    "input_schema": {"properties": {"query": {}, "document_ids": {}}},
                }
            },
        ),
        SimpleNamespace(
            name="legal_order_obligation_extraction",
            metadata={
                "mcp_tool": {
                    "category": "extraction",
                    "side_effect": "read",
                    "input_schema": {"properties": {"query": {}, "document_ids": {}}},
                }
            },
        ),
    ]
    mcp_context = SimpleNamespace(
        context_strategy=ContextStrategyTrace(query_type="factual"),
        request=SimpleNamespace(filters={"document_ids": ["order-1"]}),
        memory={},
    )

    prepared, warnings = client.preparation._prepare_tool_calls(
        query="What conditions from the CrPC bail order must the client comply with?",
        tool_calls=[
            {
                "name": "document_search",
                "args": {"query": "bail conditions"},
                "id": "call-1",
            }
        ],
        tools=tools,
        tool_by_name={tool.name: tool for tool in tools},
        active_tools=None,
        request_filters={"document_ids": ["order-1"]},
        policy=None,
        context_strategy=mcp_context.context_strategy,
        mcp_context=mcp_context,
        business_id="biz-123",
    )

    assert [call["name"] for call in prepared] == ["document_search"]
    assert prepared[0]["args"]["document_ids"] == ["order-1"]
    assert warnings == []


def test_prepare_tool_calls_does_not_inject_request_filters_into_undeclared_schema():
    client = _client_for_preparation_tests()
    tool = SimpleNamespace(
        name="generic_analysis",
        metadata={
            "mcp_tool": {
                "category": "analysis",
                "side_effect": "read",
                "input_schema": {"properties": {"query": {}}},
            }
        },
    )

    prepared, warnings = client.preparation._prepare_tool_calls(
        query="analyze this",
        tool_calls=[
            {
                "name": "generic_analysis",
                "args": {"query": "analyze this"},
                "id": "call-1",
            }
        ],
        tools=[tool],
        tool_by_name={tool.name: tool},
        active_tools=None,
        request_filters={"document_id": "doc-123", "project_id": "project-456"},
        policy=None,
        context_strategy=None,
        mcp_context=SimpleNamespace(context_strategy=None),
        business_id="biz-123",
    )

    assert warnings == []
    assert prepared[0]["args"] == {"query": "analyze this"}
