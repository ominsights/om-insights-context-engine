import json
import time
from types import SimpleNamespace

import pytest

from context_engine.adapters.mcp_server.materialization.artifact_board import (
    build_artifacts_from_result,
    ToolArtifact,
)
from context_engine.models.context_strategy import ContextStrategyTrace
from tests.unit.adapters.mcp_server._support import (
    _AuthorityGraphToolExecutor,
    _client_for_preparation_tests,
    _EchoToolExecutor,
    _RecordingToolExecutor,
)


def test_artifact_token_compaction_preserves_object_artifact_type():
    artifact = ToolArtifact(
        artifact_type="matter_brief",
        producer_tool="request_metadata",
        payload={
            "schema_version": "matter_brief.v1",
            "matter": {"title": "A v B", "court": "Civil Court"},
            "timeline_events": [
                {
                    "event_date": f"2026-01-{index:02d}",
                    "business_text": "Long procedural note " * 40,
                }
                for index in range(1, 25)
            ],
            "source_ref_guide": {
                "timeline_refs": [
                    {
                        "ref": f"business_on_date:2026-01-{index:02d}",
                        "value_excerpt": "Evidence " * 60,
                    }
                    for index in range(1, 25)
                ]
            },
        },
        schema_version="matter_brief.request.v1",
    )

    admitted, admission = artifact.admit_for(
        consumer_tool="legal_research_query_builder",
        artifact_type="matter_brief",
        contract={"target_arg": "matter_brief", "max_tokens": 300},
    )

    assert admission.truncated is True
    assert isinstance(admitted.payload, dict)
    assert admitted.payload["schema_version"] == "matter_brief.v1"
    assert isinstance(admitted.payload["matter"], dict)


def test_template_tool_artifact_source_paths_match_structured_result_contract():
    result = {
        "success": True,
        "data": {
            "structured_data": {
                "primary_query": "specific performance limitation",
                "research_results": {
                    "key_precedents": [{"title": "A v B"}],
                    "risk_notes": [],
                },
                "matter_ai_summary": {
                    "summary_sections": {"case_overview": "Dispute summary"},
                    "research_results": {"key_precedents": [{"title": "A v B"}]},
                },
            }
        },
    }
    contracts = [
        (
            "legal_research_query_builder",
            {
                "provides": ["legal_research_query"],
                "output_artifacts": {
                    "legal_research_query": {
                        "source_path": "data.structured_data",
                        "schema_version": "legal_research_query.v1",
                    }
                },
            },
            "legal_research_query",
            "primary_query",
        ),
        (
            "precedent_research",
            {
                "provides": ["research_results"],
                "output_artifacts": {
                    "research_results": {
                        "source_path": "data.structured_data.research_results",
                        "schema_version": "research_results.v1",
                    }
                },
            },
            "research_results",
            "key_precedents",
        ),
        (
            "fixture_researched_matter_brief",
            {
                "provides": ["matter_ai_summary"],
                "output_artifacts": {
                    "matter_ai_summary": {
                        "source_path": "data.structured_data.matter_ai_summary",
                        "schema_version": "matter_ai_summary.v1",
                    }
                },
            },
            "matter_ai_summary",
            "summary_sections",
        ),
    ]

    for tool_name, metadata, artifact_type, expected_key in contracts:
        artifacts = build_artifacts_from_result(
            tool_name=tool_name,
            tool_metadata=metadata,
            result_content=json.dumps(result),
        )

        assert len(artifacts) == 1
        assert artifacts[0].artifact_type == artifact_type
        assert expected_key in artifacts[0].payload


@pytest.mark.asyncio
async def test_request_metadata_context_artifact_injects_into_declared_tool_arg():
    client = _client_for_preparation_tests()
    client.tool_execution_timeout_seconds = 5.0
    client.tool_executor = _EchoToolExecutor()
    tool = SimpleNamespace(
        name="legal_research_query_builder",
        metadata={
            "mcp_tool": {
                "input_contract": {
                    "accepted_context": {
                        "matter_brief": {
                            "source": "request_metadata",
                            "target_arg": "matter_brief",
                            "required": True,
                        }
                    }
                },
                "input_schema": {"properties": {"query": {}, "matter_brief": {}}},
            }
        },
    )
    matter_brief = {"matter_id": "matter-1", "facts": ["Specific performance dispute"]}
    mcp_context = SimpleNamespace(
        request=SimpleNamespace(
            user_id="user-123",
            idempotency_key=None,
            query="build research query",
            filters={},
            metadata={"matter_brief": matter_brief},
        ),
        context_strategy=ContextStrategyTrace(),
        session_id="sess-123",
        conversation_id="conv-123",
        langchain_config=None,
    )

    await client.execution._execute_selected_tools(
        tool_calls=[
            {
                "name": "legal_research_query_builder",
                "args": {"query": "build research query"},
                "id": "call-1",
            }
        ],
        tools=[tool],
        mcp_context=mcp_context,
        business_id="biz-123",
        deadline=time.monotonic() + 10,
    )

    executed_call = client.tool_executor.calls[0][0][0]
    assert executed_call["args"]["matter_brief"] == matter_brief
    assert (
        executed_call["args"]["_artifact_context_meta"]["matter_brief"]["producer_tool"]
        == "request_metadata"
    )


@pytest.mark.asyncio
async def test_request_metadata_matter_source_packet_injects_generically():
    client = _client_for_preparation_tests()
    client.tool_execution_timeout_seconds = 5.0
    client.tool_executor = _EchoToolExecutor()
    tool = SimpleNamespace(
        name="fixture_matter_brief_refresh",
        metadata={
            "mcp_tool": {
                "input_contract": {
                    "accepted_context": {
                        "matter_source_packet": {
                            "source": "request_metadata",
                            "target_arg": "matter_source_packet",
                            "required": True,
                        }
                    }
                },
                "input_schema": {
                    "properties": {"query": {}, "matter_source_packet": {}}
                },
            }
        },
    )
    packet = {"schema_version": "matter_source_packet.v1", "matter_id": "matter-1"}
    mcp_context = SimpleNamespace(
        request=SimpleNamespace(
            user_id="user-123",
            idempotency_key=None,
            query="enrich summary",
            filters={},
            metadata={"matter_source_packet": packet},
        ),
        context_strategy=ContextStrategyTrace(),
        session_id="sess-123",
        conversation_id="conv-123",
        langchain_config=None,
    )

    await client.execution._execute_selected_tools(
        tool_calls=[
            {
                "name": "fixture_matter_brief_refresh",
                "args": {"query": "enrich summary"},
                "id": "call-1",
            }
        ],
        tools=[tool],
        mcp_context=mcp_context,
        business_id="biz-123",
        deadline=time.monotonic() + 10,
    )

    executed_call = client.tool_executor.calls[0][0][0]
    assert executed_call["args"]["matter_source_packet"] == packet
    assert (
        executed_call["args"]["_artifact_context_meta"]["matter_source_packet"][
            "producer_tool"
        ]
        == "request_metadata"
    )


@pytest.mark.asyncio
async def test_required_request_metadata_context_artifact_blocks_when_missing():
    client = _client_for_preparation_tests()
    client.tool_execution_timeout_seconds = 5.0
    client.tool_executor = _RecordingToolExecutor()
    tool = SimpleNamespace(
        name="legal_research_query_builder",
        metadata={
            "mcp_tool": {
                "input_contract": {
                    "accepted_context": {
                        "matter_brief": {
                            "source": "request_metadata",
                            "target_arg": "matter_brief",
                            "required": True,
                        }
                    }
                },
                "input_schema": {"properties": {"query": {}, "matter_brief": {}}},
            }
        },
    )
    mcp_context = SimpleNamespace(
        request=SimpleNamespace(
            user_id="user-123",
            idempotency_key=None,
            query="build research query",
            filters={},
            metadata={},
        ),
        context_strategy=ContextStrategyTrace(),
        session_id="sess-123",
        conversation_id="conv-123",
        langchain_config=None,
    )

    results, _, warnings = await client.execution._execute_selected_tools(
        tool_calls=[
            {
                "name": "legal_research_query_builder",
                "args": {"query": "build research query"},
                "id": "call-1",
            }
        ],
        tools=[tool],
        mcp_context=mcp_context,
        business_id="biz-123",
        deadline=time.monotonic() + 10,
    )

    assert client.tool_executor.calls == []
    assert warnings[-1]["code"] == "TOOL_REQUIRED_ARTIFACT_MISSING"
    payload = json.loads(results[0].content)
    assert payload["missing_artifacts"] == ["matter_brief"]


@pytest.mark.asyncio
async def test_required_non_evidence_artifact_min_items_blocks_consumer_when_insufficient():
    client = _client_for_preparation_tests()
    client.tool_execution_timeout_seconds = 5.0
    client.tool_executor = _AuthorityGraphToolExecutor(authority_count=1)
    provider = SimpleNamespace(
        name="legal_authority_search",
        metadata={
            "mcp_tool": {
                "provides": ["authority_results"],
                "output_artifacts": {
                    "authority_results": {
                        "source_path": "data",
                        "schema_version": "authority_results.v1",
                    }
                },
                "input_schema": {"properties": {"legal_research_query": {}}},
            }
        },
    )
    consumer = SimpleNamespace(
        name="precedent_research",
        metadata={
            "mcp_tool": {
                "requires": ["authority_results"],
                "input_contract": {
                    "accepted_context": {
                        "authority_results": {
                            "target_arg": "authority_results",
                            "min_items": 2,
                            "item_count_path": "results",
                            "on_insufficient": "block",
                        }
                    }
                },
                "input_schema": {"properties": {"query": {}, "authority_results": {}}},
            }
        },
    )
    mcp_context = SimpleNamespace(
        request=SimpleNamespace(user_id="user-123", idempotency_key=None, filters={}),
        context_strategy=ContextStrategyTrace(),
        session_id="sess-123",
        conversation_id="conv-123",
        langchain_config=None,
    )

    results, _, warnings = await client.execution._execute_selected_tools(
        tool_calls=[
            {
                "name": "legal_authority_search",
                "args": {"legal_research_query": {"primary_query": "lease"}},
                "id": "call-search",
            },
            {
                "name": "precedent_research",
                "args": {"query": "analyze authorities"},
                "id": "call-precedent",
            },
        ],
        tools=[provider, consumer],
        mcp_context=mcp_context,
        business_id="biz-123",
        deadline=time.monotonic() + 10,
    )

    assert len(client.tool_executor.calls) == 1
    assert client.tool_executor.calls[0][0][0]["name"] == "legal_authority_search"
    assert warnings[-1]["code"] == "ARTIFACT_INSUFFICIENT"
    payload = json.loads(results[1].content)
    assert payload["error_code"] == "ARTIFACT_INSUFFICIENT"
    assert payload["missing_artifacts"] == ["authority_results"]
