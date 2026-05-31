from types import SimpleNamespace


from context_engine.models.context_strategy import ContextStrategyTrace
from tests.unit.adapters.mcp_server._support import (
    _client_for_preparation_tests,
)


def test_explicit_retrieval_tool_uses_clean_retrieval_query_metadata():
    client = _client_for_preparation_tests()
    tool = SimpleNamespace(
        name="document_search",
        metadata={"mcp_tool": {"category": "search"}},
    )
    request = SimpleNamespace(
        metadata={"retrieval_query": "What did the court say about costs?"}
    )

    _, tool_calls, warnings = client.selection._select_explicit_tools(
        query="Matter: A v B\nCourt: District Court\n\nLawyer question:\nWhat did the court say about costs?",
        active_tools=["document_search"],
        tools=[tool],
        business_id="biz-123",
        request=request,
    )

    assert warnings == []
    assert tool_calls[0]["args"] == {"query": "What did the court say about costs?"}


def test_explicit_non_retrieval_tool_keeps_full_query_even_with_retrieval_query_metadata():
    client = _client_for_preparation_tests()
    tool = SimpleNamespace(
        name="structured_extractor",
        metadata={"mcp_tool": {"category": "analysis"}},
    )
    request = SimpleNamespace(metadata={"retrieval_query": "short search"})

    _, tool_calls, _ = client.selection._select_explicit_tools(
        query="Full extraction prompt with schema",
        active_tools=["structured_extractor"],
        tools=[tool],
        business_id="biz-123",
        request=request,
    )

    assert tool_calls[0]["args"] == {"query": "Full extraction prompt with schema"}


def test_dedupe_identical_tool_calls_collapses_same_name_and_args():
    client = _client_for_preparation_tests()
    tool_calls = [
        {"name": "document_search", "args": {"query": "lease"}, "id": "call-1"},
        {"name": "document_search", "args": {"query": "lease"}, "id": "call-2"},
        {"name": "document_search", "args": {"query": "termination"}, "id": "call-3"},
    ]

    deduped = client.preparation._dedupe_identical_tool_calls(
        tool_calls, business_id="biz-123"
    )

    assert [call["id"] for call in deduped] == ["call-1", "call-3"]


def test_collapse_duplicate_read_only_calls_preserves_first_call_for_auto_selection():
    client = _client_for_preparation_tests()
    tool = SimpleNamespace(
        name="document_search", metadata={"mcp_tool": {"side_effect": "read"}}
    )
    tool_calls = [
        {"name": "document_search", "args": {"query": "lease"}, "id": "call-1"},
        {"name": "document_search", "args": {"query": "termination"}, "id": "call-2"},
    ]

    collapsed = client.preparation._collapse_duplicate_read_only_calls(
        tool_calls,
        tool_by_name={"document_search": tool},
        active_tools=None,
        business_id="biz-123",
    )

    assert [call["id"] for call in collapsed] == ["call-1"]


def test_prepare_tool_calls_hydrates_and_coerces_template_enum_args():
    client = _client_for_preparation_tests()
    tool = SimpleNamespace(
        name="document_analyzer",
        metadata={
            "mcp_tool": {
                "category": "analysis",
                "side_effect": "read",
                "input_schema": {
                    "properties": {
                        "analysis_type": {
                            "type": "string",
                            "enum": ["summary", "qa", "brief", "key_points"],
                            "default": "qa",
                        },
                        "query": {"type": "string"},
                        "max_length": {
                            "type": "string",
                            "enum": ["brief", "standard", "detailed"],
                            "default": "standard",
                        },
                    },
                    "required": ["analysis_type", "query"],
                },
            }
        },
    )

    prepared, warnings = client.preparation._prepare_tool_calls(
        query="What do we need before the next hearing?",
        tool_calls=[
            {
                "name": "document_analyzer",
                "args": {"analysis_type": "readiness", "max_length": "extended"},
                "id": "call-1",
            }
        ],
        tools=[tool],
        tool_by_name={tool.name: tool},
        active_tools=None,
        request_filters={},
        policy=None,
        context_strategy=None,
        mcp_context=SimpleNamespace(context_strategy=None),
        business_id="biz-123",
    )

    assert warnings == []
    assert prepared[0]["args"] == {
        "analysis_type": "qa",
        "query": "What do we need before the next hearing?",
        "max_length": "detailed",
    }


def test_prepare_tool_calls_fills_missing_args_from_schema_defaults_not_query_keywords():
    client = _client_for_preparation_tests()
    tool = SimpleNamespace(
        name="document_analyzer",
        metadata={
            "mcp_tool": {
                "category": "analysis",
                "side_effect": "read",
                "input_schema": {
                    "properties": {
                        "analysis_type": {
                            "type": "string",
                            "enum": ["summary", "qa", "brief", "key_points"],
                            "default": "qa",
                        },
                        "query": {"type": "string"},
                    },
                    "required": ["analysis_type", "query"],
                },
            }
        },
    )

    prepared, warnings = client.preparation._prepare_tool_calls(
        query="Extract the key obligations from the order.",
        tool_calls=[{"name": "document_analyzer", "args": {}, "id": "call-1"}],
        tools=[tool],
        tool_by_name={tool.name: tool},
        active_tools=None,
        request_filters={},
        policy=None,
        context_strategy=None,
        mcp_context=SimpleNamespace(context_strategy=None),
        business_id="biz-123",
    )

    assert warnings == []
    assert prepared[0]["args"]["analysis_type"] == "qa"
    assert prepared[0]["args"]["query"] == "Extract the key obligations from the order."


def test_result_budget_hints_respect_tool_schema_maximum():
    client = _client_for_preparation_tests()
    client.retrieval_tool_categories = {"search"}
    tool = SimpleNamespace(
        name="retrieval_tool",
        metadata={
            "mcp_tool": {
                "category": "search",
                "side_effect": "read",
                "input_schema": {
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 25},
                    }
                },
            }
        },
    )
    tool_calls = [
        {"name": "retrieval_tool", "args": {"query": "find evidence"}, "id": "call-1"}
    ]
    mcp_context = SimpleNamespace(
        context_strategy=ContextStrategyTrace(planned={"evidence_budget_pct": 0.95}),
        request=SimpleNamespace(metadata={"effective_token_budget": 100000}),
    )

    client.preparation._apply_result_budget_hints(tool_calls, [tool], mcp_context)

    assert tool_calls[0]["args"]["limit"] == 25


def test_prepare_tool_calls_preserves_metadata_artifact_consumer_for_multi_document_overview():
    client = _client_for_preparation_tests()
    client.retrieval_tool_categories = {"search"}
    tools = [
        SimpleNamespace(
            name="evidence_finder",
            metadata={
                "mcp_tool": {
                    "category": "search",
                    "side_effect": "read",
                    "provides": ["evidence_chunks"],
                    "contract_role": "evidence_provider",
                    "input_schema": {"properties": {"query": {}, "document_ids": {}}},
                }
            },
        ),
        SimpleNamespace(
            name="document_analyzer",
            metadata={
                "mcp_tool": {
                    "category": "analysis",
                    "side_effect": "read",
                    "requires": ["evidence_chunks"],
                    "input_schema": {"properties": {"query": {}, "document_id": {}}},
                }
            },
        ),
    ]
    mcp_context = SimpleNamespace(
        context_strategy=None,
        request=SimpleNamespace(
            filters={"document_ids": ["doc-a", "doc-b", "doc-c"]},
            document_filenames=["General A.pdf", "General B.pdf", "Project Scope.txt"],
            metadata={"document_scope_origin": "explicit_user_selection"},
        ),
        memory={},
    )

    prepared, warnings = client.preparation._prepare_tool_calls(
        query="I also have other docs can you summarize them as well",
        tool_calls=[
            {
                "name": "document_analyzer",
                "args": {"query": "summarize General A.pdf"},
                "id": "call-1",
            },
            {
                "name": "document_analyzer",
                "args": {"query": "summarize General B.pdf"},
                "id": "call-2",
            },
        ],
        tools=tools,
        tool_by_name={tool.name: tool for tool in tools},
        active_tools=None,
        request_filters={"document_ids": ["doc-a", "doc-b", "doc-c"]},
        policy=None,
        context_strategy=None,
        mcp_context=mcp_context,
        business_id="biz-123",
    )

    assert warnings == []
    assert [call["name"] for call in prepared] == ["document_analyzer"]
    assert prepared[0]["args"]["query"] == "summarize General A.pdf"


def test_prepare_tool_calls_prefers_provider_only_for_uncontracted_multi_document_overview():
    client = _client_for_preparation_tests()
    client.retrieval_tool_categories = {"search"}
    tools = [
        SimpleNamespace(
            name="evidence_finder",
            metadata={
                "mcp_tool": {
                    "category": "search",
                    "side_effect": "read",
                    "provides": ["evidence_chunks"],
                    "contract_role": "evidence_provider",
                    "input_schema": {"properties": {"query": {}, "document_ids": {}}},
                }
            },
        ),
        SimpleNamespace(
            name="general_summarizer",
            metadata={
                "mcp_tool": {
                    "category": "analysis",
                    "side_effect": "read",
                    "input_schema": {"properties": {"query": {}}},
                }
            },
        ),
    ]
    mcp_context = SimpleNamespace(
        context_strategy=None,
        request=SimpleNamespace(
            filters={"document_ids": ["doc-a", "doc-b", "doc-c"]},
            document_filenames=["General A.pdf", "General B.pdf", "Project Scope.txt"],
            metadata={"document_scope_origin": "explicit_user_selection"},
        ),
        memory={},
    )

    prepared, warnings = client.preparation._prepare_tool_calls(
        query="I also have other docs can you summarize them as well",
        tool_calls=[
            {
                "name": "general_summarizer",
                "args": {"query": "summarize all selected docs"},
                "id": "call-1",
            },
        ],
        tools=tools,
        tool_by_name={tool.name: tool for tool in tools},
        active_tools=None,
        request_filters={"document_ids": ["doc-a", "doc-b", "doc-c"]},
        policy=None,
        context_strategy=None,
        mcp_context=mcp_context,
        business_id="biz-123",
    )

    assert warnings == []
    assert [call["name"] for call in prepared] == ["evidence_finder"]
    assert (
        prepared[0]["args"]["query"]
        == "I also have other docs can you summarize them as well"
    )
    assert prepared[0]["args"]["document_ids"] == ["doc-a", "doc-b", "doc-c"]
