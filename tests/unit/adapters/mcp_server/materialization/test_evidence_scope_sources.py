from types import SimpleNamespace


from context_engine.evidence.models import (
    EvidenceBudget,
    EvidencePlan,
    EvidencePlanNode,
    EvidenceScope,
)
from tests.unit.adapters.mcp_server._support import (
    _client_for_preparation_tests,
)


def test_optional_evidence_tool_materializes_with_active_focus_scope():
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
        {"name": "research_tool", "args": {"query": "tell me more"}, "id": "call-1"}
    ]
    mcp_context = SimpleNamespace(
        request=SimpleNamespace(query="tell me more", filters={}, metadata={}),
        policy=None,
        memory={"active_focus": {"focus_type": "document", "document_id": "doc-prior"}},
    )

    updated, inserted, warnings = (
        client.materialization._auto_materialize_missing_providers(
            tool_calls,
            [provider, consumer],
            {"document_search": provider, "research_tool": consumer},
            mcp_context,
        )
    )

    assert inserted == ["document_search"]
    assert updated[0]["name"] == "document_search"
    assert updated[0]["args"]["document_ids"] == ["doc-prior"]
    assert updated[1]["_optional_materialized_artifacts"] == ["evidence_chunks"]
    assert warnings[-1]["code"] == "AUTO_MATERIALIZATION_APPLIED"


def test_optional_evidence_tool_materializes_with_active_project_scope():
    client = _client_for_preparation_tests()
    provider = SimpleNamespace(
        name="document_search",
        metadata={
            "mcp_tool": {
                "category": "search",
                "side_effect": "read",
                "provides": ["evidence_chunks"],
                "input_schema": {
                    "properties": {"query": {}, "project_id": {}, "limit": {}}
                },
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
        {"name": "research_tool", "args": {"query": "tell me more"}, "id": "call-1"}
    ]
    mcp_context = SimpleNamespace(
        request=SimpleNamespace(query="tell me more", filters={}, metadata={}),
        policy=None,
        memory={"active_focus": {"focus_type": "project", "project_id": "proj-prior"}},
    )

    updated, inserted, warnings = (
        client.materialization._auto_materialize_missing_providers(
            tool_calls,
            [provider, consumer],
            {"document_search": provider, "research_tool": consumer},
            mcp_context,
        )
    )

    assert inserted == ["document_search"]
    assert updated[0]["name"] == "document_search"
    assert updated[0]["args"]["project_id"] == "proj-prior"
    assert updated[1]["_optional_materialized_artifacts"] == ["evidence_chunks"]
    assert warnings[-1]["code"] == "AUTO_MATERIALIZATION_APPLIED"


def test_apply_evidence_plan_uses_document_list_scope_for_provider():
    client = _client_for_preparation_tests()
    provider = SimpleNamespace(
        name="document_search",
        metadata={
            "mcp_tool": {
                "category": "search",
                "side_effect": "read",
                "provides": ["evidence_chunks"],
                "input_schema": {
                    "properties": {"query": {}, "document_ids": {}, "limit": {}}
                },
            }
        },
    )
    consumer = SimpleNamespace(
        name="risk_tool",
        metadata={
            "mcp_tool": {
                "category": "analysis",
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
    plan = EvidencePlan(
        status="planned",
        planning_mode="test",
        nodes=[
            EvidencePlanNode(
                node_id="ev-1",
                artifact_type="evidence_chunks",
                provider_tool="document_search",
                target_tools=["risk_tool"],
                query="matter risks",
                scope=EvidenceScope(document_ids=["doc-1"], scope_source="test"),
                budget=EvidenceBudget(max_items=7, max_tokens=3000),
            )
        ],
    )
    tool_calls = [{"name": "risk_tool", "args": {"query": "risks"}, "id": "call-1"}]
    mcp_context = SimpleNamespace(evidence_plan=plan)

    updated, inserted, warnings = client.materialization._apply_evidence_plan(
        tool_calls=tool_calls,
        tools=[provider, consumer],
        tool_by_name={"document_search": provider, "risk_tool": consumer},
        mcp_context=mcp_context,
    )

    assert inserted == ["document_search"]
    assert [call["name"] for call in updated] == ["document_search", "risk_tool"]
    assert updated[0]["args"] == {
        "query": "matter risks",
        "document_ids": ["doc-1"],
        "limit": 7,
    }
    assert updated[1]["_optional_materialized_artifacts"] == ["evidence_chunks"]
    assert warnings[0]["code"] == "EVIDENCE_PLAN_APPLIED"


def test_auto_materialization_does_not_override_evidence_plan_no_evidence_decision():
    client = _client_for_preparation_tests()
    provider = SimpleNamespace(
        name="document_search",
        metadata={
            "mcp_tool": {
                "category": "search",
                "side_effect": "read",
                "provides": ["evidence_chunks"],
                "input_schema": {"properties": {"query": {}, "document_id": {}}},
            }
        },
    )
    consumer = SimpleNamespace(
        name="risk_tool",
        metadata={
            "mcp_tool": {
                "category": "analysis",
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
        {"name": "risk_tool", "args": {"query": "general risks"}, "id": "call-1"}
    ]
    mcp_context = SimpleNamespace(
        request=SimpleNamespace(
            query="general risks", filters={"document_id": "doc-1"}, metadata={}
        ),
        evidence_plan=EvidencePlan(
            status="no_evidence_needed", planning_mode="hybrid_llm_validated"
        ),
        policy=None,
        memory={},
    )

    updated, inserted, warnings = (
        client.materialization._auto_materialize_missing_providers(
            tool_calls,
            [provider, consumer],
            {"document_search": provider, "risk_tool": consumer},
            mcp_context,
        )
    )

    assert updated == tool_calls
    assert inserted == []
    assert warnings == []


def test_required_evidence_tool_does_not_search_documents_for_unscoped_general_query():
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
        name="document_dependent_tool",
        metadata={
            "mcp_tool": {
                "category": "analysis",
                "side_effect": "read",
                "requires": ["evidence_chunks"],
                "input_schema": {"properties": {"query": {}}},
            }
        },
    )
    tool_calls = [
        {
            "name": "document_dependent_tool",
            "args": {"query": "what is the general rule?"},
            "id": "call-1",
        }
    ]
    mcp_context = SimpleNamespace(
        request=SimpleNamespace(
            query="what is the general rule?", filters={}, metadata={}
        ),
        policy=None,
        memory={},
    )

    updated, inserted, warnings = (
        client.materialization._auto_materialize_missing_providers(
            tool_calls,
            [provider, consumer],
            {"document_search": provider, "document_dependent_tool": consumer},
            mcp_context,
        )
    )

    assert updated == tool_calls
    assert inserted == []
    assert [warning["code"] for warning in warnings] == [
        "EVIDENCE_SCOPE_REQUIRED",
        "UNSCOPED_EVIDENCE_CONSUMER_SKIPPED",
    ]
