import json
import time
from types import SimpleNamespace

import pytest

from context_engine.evidence.models import (
    EvidenceBudget,
    EvidencePlan,
    EvidencePlanNode,
    EvidenceScope,
)
from context_engine.models.context_strategy import ContextStrategyTrace
from tests.unit.adapters.mcp_server._support import (
    _client_for_preparation_tests,
    _EvidenceGraphToolExecutor,
)


def test_optional_evidence_tool_materializes_with_trusted_scope():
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
            "args": {"query": "research this matter"},
            "id": "call-1",
        }
    ]
    mcp_context = SimpleNamespace(
        request=SimpleNamespace(
            query="research this matter",
            filters={"document_id": "doc-123"},
            metadata={},
        ),
        policy=None,
        memory={},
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
    assert updated[0]["args"]["document_id"] == "doc-123"
    assert updated[1]["_optional_materialized_artifacts"] == ["evidence_chunks"]
    assert warnings[-1]["code"] == "AUTO_MATERIALIZATION_APPLIED"


def test_optional_evidence_tool_does_not_auto_materialize_when_ce_plan_declines_evidence():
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
        {"name": "risk_tool", "args": {"query": "general risk framing"}, "id": "call-1"}
    ]
    mcp_context = SimpleNamespace(
        request=SimpleNamespace(
            query="general risk framing",
            filters={"document_id": "doc-123"},
            metadata={},
        ),
        policy=None,
        memory={},
        evidence_plan=EvidencePlan(
            status="no_evidence_needed", planning_mode="hybrid_llm_validated"
        ),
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


def test_apply_evidence_plan_inserts_provider_and_marks_optional_consumer():
    client = _client_for_preparation_tests()
    provider = SimpleNamespace(
        name="document_search",
        metadata={
            "mcp_tool": {
                "category": "retrieval",
                "side_effect": "read",
                "provides": ["evidence_chunks"],
                "input_schema": {
                    "properties": {"query": {}, "document_id": {}, "limit": {}}
                },
            }
        },
    )
    consumer = SimpleNamespace(
        name="risk_tool",
        metadata={
            "mcp_tool": {
                "requires": [],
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
    strategy = ContextStrategyTrace()
    mcp_context = SimpleNamespace(
        context_strategy=strategy,
        evidence_plan=EvidencePlan(
            status="planned",
            planning_mode="hybrid_llm_validated",
            nodes=[
                EvidencePlanNode(
                    node_id="ev_123",
                    artifact_type="evidence_chunks",
                    provider_tool="document_search",
                    required=False,
                    target_tools=["risk_tool"],
                    query="risks from selected order",
                    scope=EvidenceScope(
                        document_id="doc-123", scope_source="selected_document"
                    ),
                    budget=EvidenceBudget(
                        max_items=4, max_tokens=2000, timeout_ms=5000
                    ),
                )
            ],
        ),
    )

    updated, inserted, warnings = client.materialization._apply_evidence_plan(
        tool_calls=[
            {"name": "risk_tool", "args": {"query": "risk"}, "id": "call-risk"}
        ],
        tools=[provider, consumer],
        tool_by_name={"document_search": provider, "risk_tool": consumer},
        mcp_context=mcp_context,
    )

    assert inserted == ["document_search"]
    assert [call["name"] for call in updated] == ["document_search", "risk_tool"]
    assert updated[0]["args"] == {
        "query": "risks from selected order",
        "document_id": "doc-123",
        "limit": 4,
    }
    assert updated[0]["_evidence_plan_node_id"] == "ev_123"
    assert updated[1]["_optional_materialized_artifacts"] == ["evidence_chunks"]
    assert updated[1]["_evidence_plan_requirements"]["evidence_chunks"] == [
        {
            "node_id": "ev_123",
            "artifact_type": "evidence_chunks",
            "required": False,
            "min_items": 1,
            "requires_citations": False,
            "on_insufficient": "degrade",
        }
    ]
    assert [warning["code"] for warning in warnings] == ["EVIDENCE_PLAN_APPLIED"]
    assert strategy.actual.auto_inserted_tools == ["document_search"]


@pytest.mark.asyncio
async def test_evidence_plan_provider_artifact_feeds_required_consumer():
    client = _client_for_preparation_tests()
    client.tool_execution_timeout_seconds = 5.0
    client.tool_executor = _EvidenceGraphToolExecutor()
    provider = SimpleNamespace(
        name="document_search",
        metadata={
            "mcp_tool": {
                "category": "retrieval",
                "side_effect": "read",
                "provides": ["evidence_chunks"],
                "output_artifacts": {
                    "evidence_chunks": {
                        "source_path": "data",
                        "schema_version": "evidence_chunks.v1",
                        "rank_by": "score",
                    }
                },
                "input_schema": {
                    "properties": {"query": {}, "document_id": {}, "limit": {}}
                },
            }
        },
    )
    consumer = SimpleNamespace(
        name="document_analyzer",
        metadata={
            "mcp_tool": {
                "requires": ["evidence_chunks"],
                "input_contract": {
                    "accepted_context": {
                        "evidence_chunks": {
                            "mode": "required",
                            "target_arg": "evidence_chunks",
                            "max_items": 3,
                            "max_tokens": 1000,
                            "prefer": "top_ranked",
                        }
                    }
                },
                "input_schema": {"properties": {"query": {}}},
            }
        },
    )
    mcp_context = SimpleNamespace(
        request=SimpleNamespace(
            user_id="user-123", idempotency_key=None, filters={"document_id": "doc-123"}
        ),
        context_strategy=ContextStrategyTrace(),
        session_id="sess-123",
        conversation_id="conv-123",
        langchain_config=None,
        evidence_plan=EvidencePlan(
            status="planned",
            planning_mode="deterministic_contract",
            nodes=[
                EvidencePlanNode(
                    node_id="ev_required",
                    artifact_type="evidence_chunks",
                    provider_tool="document_search",
                    required=True,
                    target_tools=["document_analyzer"],
                    query="compliance affidavit before next date",
                    scope=EvidenceScope(
                        document_id="doc-123", scope_source="selected_document"
                    ),
                    budget=EvidenceBudget(
                        max_items=3, max_tokens=1000, timeout_ms=5000
                    ),
                )
            ],
        ),
    )
    planned_calls, _, _ = client.materialization._apply_evidence_plan(
        tool_calls=[
            {
                "name": "document_analyzer",
                "args": {"query": "summarize obligation"},
                "id": "call-analysis",
            }
        ],
        tools=[provider, consumer],
        tool_by_name={"document_search": provider, "document_analyzer": consumer},
        mcp_context=mcp_context,
    )

    results, executed, warnings = await client.execution._execute_selected_tools(
        tool_calls=planned_calls,
        tools=[provider, consumer],
        mcp_context=mcp_context,
        business_id="biz-123",
        deadline=time.monotonic() + 10,
    )

    assert [warning["code"] for warning in warnings] == []
    assert [call["name"] for call in executed] == [
        "document_search",
        "document_analyzer",
    ]
    assert len(client.tool_executor.calls) == 2
    consumer_call = client.tool_executor.calls[1][0][0]
    assert consumer_call["name"] == "document_analyzer"
    assert consumer_call["args"]["evidence_chunks"][0]["excerpt"].startswith(
        "The order requires"
    )
    assert json.loads(results[1].content)["data"]["received_evidence"] is True
    assert mcp_context.context_strategy.actual.artifact_count == 1
    assert mcp_context.context_strategy.actual.artifact_admission_count == 1


@pytest.mark.asyncio
async def test_required_evidence_blocks_when_provider_returns_too_few_items():
    client = _client_for_preparation_tests()
    client.tool_execution_timeout_seconds = 5.0
    client.tool_executor = _EvidenceGraphToolExecutor()
    provider = SimpleNamespace(
        name="document_search",
        metadata={
            "mcp_tool": {
                "category": "retrieval",
                "side_effect": "read",
                "provides": ["evidence_chunks"],
                "output_artifacts": {
                    "evidence_chunks": {
                        "source_path": "data",
                        "schema_version": "evidence_chunks.v1",
                        "rank_by": "score",
                    }
                },
                "input_schema": {
                    "properties": {"query": {}, "document_id": {}, "limit": {}}
                },
            }
        },
    )
    consumer = SimpleNamespace(
        name="document_analyzer",
        metadata={
            "mcp_tool": {
                "requires": ["evidence_chunks"],
                "input_contract": {
                    "accepted_context": {
                        "evidence_chunks": {
                            "mode": "required",
                            "target_arg": "evidence_chunks",
                            "max_items": 3,
                            "max_tokens": 1000,
                        }
                    }
                },
                "input_schema": {"properties": {"query": {}}},
            }
        },
    )
    mcp_context = SimpleNamespace(
        request=SimpleNamespace(
            user_id="user-123", idempotency_key=None, filters={"document_id": "doc-123"}
        ),
        context_strategy=ContextStrategyTrace(),
        session_id="sess-123",
        conversation_id="conv-123",
        langchain_config=None,
        evidence_plan=EvidencePlan(
            status="planned",
            planning_mode="deterministic_contract",
            nodes=[
                EvidencePlanNode(
                    node_id="ev_required",
                    artifact_type="evidence_chunks",
                    provider_tool="document_search",
                    required=True,
                    target_tools=["document_analyzer"],
                    query="compliance affidavit before next date",
                    scope=EvidenceScope(
                        document_id="doc-123", scope_source="selected_document"
                    ),
                    budget=EvidenceBudget(
                        max_items=3, max_tokens=1000, timeout_ms=5000
                    ),
                    min_items=2,
                    on_insufficient="block",
                )
            ],
        ),
    )
    planned_calls, _, _ = client.materialization._apply_evidence_plan(
        tool_calls=[
            {
                "name": "document_analyzer",
                "args": {"query": "summarize obligation"},
                "id": "call-analysis",
            }
        ],
        tools=[provider, consumer],
        tool_by_name={"document_search": provider, "document_analyzer": consumer},
        mcp_context=mcp_context,
    )

    results, executed, warnings = await client.execution._execute_selected_tools(
        tool_calls=planned_calls,
        tools=[provider, consumer],
        mcp_context=mcp_context,
        business_id="biz-123",
        deadline=time.monotonic() + 10,
    )

    assert [call["name"] for call in executed] == [
        "document_search",
        "document_analyzer",
    ]
    assert len(client.tool_executor.calls) == 1
    assert client.tool_executor.calls[0][0][0]["name"] == "document_search"
    assert warnings[-1]["code"] == "EVIDENCE_INSUFFICIENT"
    payload = json.loads(results[1].content)
    assert payload["error_code"] == "EVIDENCE_INSUFFICIENT"
    assert payload["missing_artifacts"] == ["evidence_chunks"]
