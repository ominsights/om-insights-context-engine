from types import SimpleNamespace


from tests.unit.adapters.mcp_server._support import (
    _client_for_preparation_tests,
)


def test_auto_materialization_base_args_uses_active_document_focus():
    client = _client_for_preparation_tests()
    mcp_context = SimpleNamespace(
        request=SimpleNamespace(query="summarize payment impact", filters={}),
        memory={
            "active_focus": {
                "focus_type": "document",
                "document_id": "doc-active-123",
                "document_filename": "02_Vendor_Services_Agreement_and_Change_Orders.docx",
            }
        },
    )

    args = client.materialization._auto_materialization_base_args(mcp_context, [])

    assert args["query"] == "summarize payment impact"
    assert args["document_id"] == "doc-active-123"


def test_auto_materialization_base_args_does_not_treat_focus_filename_as_scope():
    client = _client_for_preparation_tests()
    mcp_context = SimpleNamespace(
        request=SimpleNamespace(query="summarize payment impact", filters={}),
        memory={
            "active_focus": {
                "focus_type": "document",
                "document_filename": "02_Vendor_Services_Agreement_and_Change_Orders.docx",
            }
        },
    )

    args = client.materialization._auto_materialization_base_args(mcp_context, [])

    assert args == {"query": "summarize payment impact"}


def test_auto_materialization_base_args_uses_concrete_document_list_filter_for_provider():
    client = _client_for_preparation_tests()
    client.retrieval_tool_categories = {"search"}
    provider = SimpleNamespace(
        name="document_search",
        metadata={
            "mcp_tool": {
                "category": "search",
                "provides": ["evidence_chunks"],
                "input_schema": {"properties": {"query": {}, "document_ids": {}}},
            }
        },
    )
    mcp_context = SimpleNamespace(
        request=SimpleNamespace(
            query="summarize the other docs",
            filters={"document_ids": ["doc-a", "doc-b"]},
            document_filenames=["General A.pdf", "General B.pdf"],
            metadata={"document_scope_origin": "explicit_user_selection"},
        ),
        memory={},
    )

    args = client.materialization._auto_materialization_base_args(
        mcp_context, [], provider
    )

    assert args["query"] == "summarize the other docs"
    assert args["document_ids"] == ["doc-a", "doc-b"]


def test_auto_materialization_scope_values_do_not_mix_document_labels_with_ids():
    client = _client_for_preparation_tests()
    mcp_context = SimpleNamespace(
        request=SimpleNamespace(
            query="summarize selected file",
            filters={"document_id": "doc-123"},
            document_filenames=["Selected Contract.pdf"],
            metadata={"document_scope_origin": "selected_document"},
        ),
        memory={},
    )

    assert client.materialization._request_document_scope_values(mcp_context) == [
        "doc-123"
    ]


def test_optional_evidence_tool_does_not_materialize_without_trusted_scope():
    client = _client_for_preparation_tests()
    provider = SimpleNamespace(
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
    consumer = SimpleNamespace(
        name="research_tool",
        metadata={
            "mcp_tool": {
                "category": "research",
                "side_effect": "read",
                "requires": [],
                "input_contract": {
                    "accepted_context": {
                        "evidence_chunks": {
                            "mode": "optional_when_scoped",
                            "target_arg": "evidence_chunks",
                        }
                    }
                },
                "input_schema": {"properties": {"query": {}}},
            }
        },
    )
    tool_calls = [
        {
            "name": "research_tool",
            "args": {"query": "general research question"},
            "id": "call-1",
        }
    ]
    mcp_context = SimpleNamespace(
        request=SimpleNamespace(
            query="general research question", filters={}, metadata={}
        ),
        policy=None,
    )

    updated, inserted, warnings = (
        client.materialization._auto_materialize_missing_providers(
            tool_calls,
            [provider, consumer],
            {"document_search": provider, "research_tool": consumer},
            mcp_context,
        )
    )

    assert updated == tool_calls
    assert inserted == []
    assert [warning["code"] for warning in warnings] == []


def test_auto_materialization_resolves_transitive_artifact_chain_before_execution():
    client = _client_for_preparation_tests()
    client.auto_materialization_max_insertions = 4
    query_builder = SimpleNamespace(
        name="legal_research_query_builder",
        metadata={
            "mcp_tool": {
                "side_effect": "read",
                "provides": ["legal_research_query"],
                "input_schema": {"properties": {"query": {}, "matter_brief": {}}},
            }
        },
    )
    authority_search = SimpleNamespace(
        name="legal_authority_search",
        metadata={
            "mcp_tool": {
                "side_effect": "read",
                "requires": ["legal_research_query"],
                "provides": ["authority_results"],
                "input_schema": {"properties": {"legal_research_query": {}}},
            }
        },
    )
    precedent = SimpleNamespace(
        name="precedent_research",
        metadata={
            "mcp_tool": {
                "side_effect": "read",
                "requires": ["legal_research_query", "authority_results"],
                "provides": ["research_results"],
                "input_schema": {
                    "properties": {"legal_research_query": {}, "authority_results": {}}
                },
            }
        },
    )
    summary = SimpleNamespace(
        name="fixture_researched_matter_brief",
        metadata={
            "mcp_tool": {
                "side_effect": "read",
                "requires": ["research_results"],
                "input_schema": {"properties": {"research_results": {}}},
            }
        },
    )
    tools = [query_builder, authority_search, precedent, summary]
    tool_by_name = {tool.name: tool for tool in tools}
    tool_calls = [
        {
            "name": "fixture_researched_matter_brief",
            "args": {"query": "summarize matter"},
            "id": "call-final",
        }
    ]
    mcp_context = SimpleNamespace(
        request=SimpleNamespace(query="summarize matter", filters={}, metadata={}),
        policy=SimpleNamespace(max_tool_calls=5),
        memory={},
    )

    updated, inserted, warnings = (
        client.materialization._auto_materialize_missing_providers(
            tool_calls, tools, tool_by_name, mcp_context
        )
    )

    assert inserted == [
        "precedent_research",
        "legal_authority_search",
        "legal_research_query_builder",
    ]
    assert [call["name"] for call in updated] == [
        "legal_research_query_builder",
        "legal_authority_search",
        "precedent_research",
        "fixture_researched_matter_brief",
    ]
    assert [warning["code"] for warning in warnings] == ["AUTO_MATERIALIZATION_APPLIED"]


def test_policy_allowed_tools_keeps_transitive_artifact_providers():
    client = _client_for_preparation_tests()
    query_builder = SimpleNamespace(
        name="legal_research_query_builder",
        metadata={
            "mcp_tool": {
                "side_effect": "read",
                "selection_visibility": "query_scoped",
                "provides": ["legal_research_query"],
            }
        },
    )
    authority_search = SimpleNamespace(
        name="legal_authority_search",
        metadata={
            "mcp_tool": {
                "side_effect": "read",
                "selection_visibility": "query_scoped",
                "requires": ["legal_research_query"],
                "provides": ["authority_results"],
            }
        },
    )
    precedent = SimpleNamespace(
        name="precedent_research",
        metadata={
            "mcp_tool": {
                "side_effect": "read",
                "requires": ["legal_research_query", "authority_results"],
                "provides": ["research_results"],
            }
        },
    )
    summary = SimpleNamespace(
        name="fixture_researched_matter_brief",
        metadata={
            "mcp_tool": {
                "side_effect": "read",
                "selection_visibility": "explicit_only",
                "requires": ["research_results"],
            }
        },
    )
    tools = [query_builder, authority_search, precedent, summary]
    policy = SimpleNamespace(
        allowed_tools=["fixture_researched_matter_brief"], blocked_tools=None
    )

    filtered = client.discovery._filter_tools_by_policy(tools, policy)

    assert {tool.name for tool in filtered} == {
        "legal_research_query_builder",
        "legal_authority_search",
        "precedent_research",
        "fixture_researched_matter_brief",
    }


def test_policy_allowed_tools_keeps_safe_optional_context_providers_available():
    client = _client_for_preparation_tests()
    document_search = SimpleNamespace(
        name="document_search",
        metadata={
            "mcp_tool": {
                "side_effect": "read",
                "selection_visibility": "auto_selectable",
                "provides": ["evidence_chunks"],
            }
        },
    )
    enrichment = SimpleNamespace(
        name="fixture_matter_brief_refresh",
        metadata={
            "mcp_tool": {
                "side_effect": "read",
                "selection_visibility": "explicit_only",
                "input_contract": {
                    "accepted_context": {
                        "evidence_chunks": {
                            "mode": "optional_when_scoped",
                            "target_arg": "evidence_chunks",
                        }
                    }
                },
            }
        },
    )
    unrelated = SimpleNamespace(
        name="legal_risk_analyzer",
        metadata={"mcp_tool": {"side_effect": "read", "provides": ["risk_results"]}},
    )
    policy = SimpleNamespace(
        allowed_tools=["fixture_matter_brief_refresh"], blocked_tools=None
    )

    filtered = client.discovery._filter_tools_by_policy(
        [document_search, enrichment, unrelated], policy
    )

    assert {tool.name for tool in filtered} == {
        "document_search",
        "fixture_matter_brief_refresh",
    }
