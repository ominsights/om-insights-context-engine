from __future__ import annotations

import asyncio
import copy
import json
import time
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import ToolMessage

from context_engine.adapters.mcp_server.adapter import MCPServerToolStageAdapter
from context_engine.models.context_strategy import ContextStrategyTrace


class _AuthorityChainToolExecutor:
    def __init__(
        self,
        *,
        authority_count: int = 2,
        key_precedent_count: int = 1,
        phase_sleep_seconds: float = 0.0,
    ) -> None:
        self.authority_count = authority_count
        self.key_precedent_count = key_precedent_count
        self.phase_sleep_seconds = phase_sleep_seconds
        self.calls: list[dict[str, Any]] = []

    async def execute(self, tool_calls, tools, **kwargs):
        self.calls.append(
            {
                "tool_calls": copy.deepcopy(tool_calls),
                "kwargs": copy.deepcopy(kwargs),
            }
        )
        if self.phase_sleep_seconds:
            await asyncio.sleep(self.phase_sleep_seconds)
        return [
            ToolMessage(
                content=json.dumps(self._result_for(call)),
                tool_call_id=call["id"],
                name=call["name"],
            )
            for call in tool_calls
        ]

    def _result_for(self, call: dict[str, Any]) -> dict[str, Any]:
        name = call["name"]
        args = call.get("args") or {}
        if name == "document_search":
            return {
                "success": True,
                "data": [
                    {
                        "content": "The selected matter facts mention delay condonation under Section 5.",
                        "document_id": args.get("document_id") or "doc-from-project",
                        "project_id": args.get("project_id"),
                        "score": 0.93,
                    }
                ],
            }
        if name == "legal_research_query_builder":
            return {
                "success": True,
                "data": {
                    "structured_data": {
                        "primary_query": "Section 5 Limitation Act delay condonation sufficient cause",
                        "alternative_queries": [
                            "delay condonation sufficient cause high court"
                        ],
                        "legal_issues": ["delay condonation"],
                        "acts_sections": ["Section 5 Limitation Act"],
                        "jurisdiction": "india",
                        "court_level": "all",
                        "result_limit": 4,
                    }
                },
            }
        if name == "legal_authority_search":
            results = [
                {
                    "provider": "indian_kanoon",
                    "document_id": f"ik-{index}",
                    "title": f"Authority {index}",
                    "court": "Supreme Court of India",
                    "date": "2020-01-01",
                    "citations": [f"(2020) {index + 1} SCC 1"],
                    "url": f"https://api.indiankanoon.org/doc/ik-{index}/",
                    "score": 0.95 - index / 100,
                }
                for index in range(self.authority_count)
            ]
            return {
                "success": True,
                "data": {
                    "authority_results": {
                        "schema_version": "authority_results.v1",
                        "status": "completed" if results else "failed",
                        "query": args.get("legal_research_query"),
                        "results": results,
                        "warnings": []
                        if results
                        else [{"code": "NO_RESULTS", "message": "No authorities"}],
                        "provider_metadata": {
                            "provider": "indian_kanoon",
                            "result_limit": 4,
                        },
                    }
                },
            }
        if name == "precedent_research":
            key_precedents = [
                {
                    "title": f"Authority {index}",
                    "citation": f"(2020) {index + 1} SCC 1",
                    "court": "Supreme Court of India",
                    "date": "2020-01-01",
                    "ratio": "Sufficient cause must be assessed on facts.",
                    "application": "Applies to delay condonation risk.",
                    "provider": "indian_kanoon",
                    "document_id": f"ik-{index}",
                    "url": f"https://api.indiankanoon.org/doc/ik-{index}/",
                }
                for index in range(self.key_precedent_count)
            ]
            return {
                "success": True,
                "data": {
                    "structured_data": {
                        "status": "completed" if key_precedents else "partial",
                        "research_results": {
                            "summary": "Provider-backed authorities were reviewed.",
                            "key_precedents": key_precedents,
                            "distinguishing_factors": [],
                            "statutory_provisions": ["Section 5 Limitation Act"],
                            "practical_implications": [
                                "Verify delay facts against court record."
                            ],
                            "authority_refs": [
                                item["document_id"] for item in key_precedents
                            ],
                            "warnings": []
                            if key_precedents
                            else [{"code": "THIN_AUTHORITIES"}],
                        },
                    }
                },
            }
        if name == "fixture_researched_matter_brief":
            return {
                "success": True,
                "data": {
                    "structured_data": {
                        "status": "completed",
                        "matter_ai_summary": {
                            "schema_version": "matter_ai_summary.v1",
                            "headline": "Delay condonation matter needs evidence-backed review.",
                            "summary_sections": {
                                "case_overview": "The matter concerns delay condonation.",
                                "current_status": "Imported from CNR.",
                                "key_issues": ["Delay condonation"],
                                "precedent_summary": "Authorities discuss sufficient cause.",
                                "risk_flags": [],
                                "lawyer_attention_points": ["Verify limitation dates."],
                                "source_refs": ["matter_brief", "ik-0"],
                            },
                            "warnings": [],
                            "model_metadata": {"tool": name},
                        },
                    }
                },
            }
        return {"success": True, "data": {"tool": name}}


def _client(executor: _AuthorityChainToolExecutor) -> MCPServerToolStageAdapter:
    client = MCPServerToolStageAdapter(
        transport=None,
        language_model_client=None,
        tool_loader=None,
        tool_selector=None,
        tool_executor=executor,
        request_deadline_seconds=24,
        tool_execution_timeout_seconds=18,
        auto_materialization_max_insertions=4,
    )
    return client


def _tool(name: str, metadata: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(name=name, metadata={"mcp_tool": {"slug": name, **metadata}})


def _legal_chain_tools(
    *, include_document_search: bool = False
) -> list[SimpleNamespace]:
    tools = [
        _tool(
            "legal_research_query_builder",
            {
                "side_effect": "read",
                "provides": ["legal_research_query"],
                "input_schema": {"properties": {"query": {}, "matter_brief": {}}},
                "input_contract": {
                    "accepted_context": {
                        "matter_brief": {
                            "source": "request_metadata",
                            "target_arg": "matter_brief",
                            "max_tokens": 2000,
                            "required": False,
                        }
                    }
                },
                "output_artifacts": {
                    "legal_research_query": {
                        "source_path": "data.structured_data",
                        "schema_version": "legal_research_query.v1",
                    }
                },
            },
        ),
        _tool(
            "legal_authority_search",
            {
                "side_effect": "read",
                "requires": ["legal_research_query"],
                "provides": ["authority_results"],
                "input_schema": {
                    "properties": {"legal_research_query": {}, "query": {}, "limit": {}}
                },
                "input_contract": {
                    "accepted_context": {
                        "legal_research_query": {
                            "target_arg": "legal_research_query",
                            "min_items": 1,
                            "on_insufficient": "block",
                        }
                    }
                },
                "output_artifacts": {
                    "authority_results": {
                        "source_path": "data.authority_results",
                        "schema_version": "authority_results.v1",
                        "rank_by": "score",
                    }
                },
            },
        ),
        _tool(
            "precedent_research",
            {
                "side_effect": "read",
                "requires": ["legal_research_query", "authority_results"],
                "provides": ["research_results"],
                "input_schema": {
                    "properties": {
                        "query": {},
                        "legal_research_query": {},
                        "authority_results": {},
                        "evidence_chunks": {},
                    }
                },
                "input_contract": {
                    "accepted_context": {
                        "legal_research_query": {
                            "target_arg": "legal_research_query",
                            "max_tokens": 1500,
                            "on_insufficient": "block",
                        },
                        "authority_results": {
                            "target_arg": "authority_results",
                            "min_items": 1,
                            "item_count_path": "results",
                            "on_insufficient": "block",
                            "max_items": 8,
                            "max_tokens": 6000,
                        },
                        "evidence_chunks": {
                            "mode": "optional_when_scoped",
                            "target_arg": "evidence_chunks",
                            "min_items": 1,
                            "on_insufficient": "degrade",
                            "max_items": 10,
                            "max_tokens": 5000,
                        },
                    }
                },
                "output_artifacts": {
                    "research_results": {
                        "source_path": "data.structured_data.research_results",
                        "schema_version": "research_results.v1",
                    }
                },
            },
        ),
        _tool(
            "fixture_researched_matter_brief",
            {
                "side_effect": "read",
                "selection_visibility": "explicit_only",
                "requires": ["research_results"],
                "provides": ["matter_ai_summary"],
                "input_schema": {
                    "properties": {
                        "query": {},
                        "matter_brief": {},
                        "research_results": {},
                    }
                },
                "input_contract": {
                    "accepted_context": {
                        "matter_brief": {
                            "source": "request_metadata",
                            "target_arg": "matter_brief",
                            "required": True,
                            "max_tokens": 2000,
                            "on_insufficient": "block",
                        },
                        "research_results": {
                            "target_arg": "research_results",
                            "min_items": 1,
                            "item_count_path": "key_precedents",
                            "on_insufficient": "block",
                            "max_tokens": 7000,
                        },
                    }
                },
                "output_artifacts": {
                    "matter_ai_summary": {
                        "source_path": "data.structured_data.matter_ai_summary",
                        "schema_version": "matter_ai_summary.v1",
                    }
                },
            },
        ),
    ]
    if include_document_search:
        tools.insert(
            0,
            _tool(
                "document_search",
                {
                    "category": "search",
                    "side_effect": "read",
                    "provides": ["evidence_chunks"],
                    "input_schema": {
                        "properties": {
                            "query": {},
                            "document_id": {},
                            "document_ids": {},
                            "project_id": {},
                            "limit": {},
                        }
                    },
                    "output_artifacts": {
                        "evidence_chunks": {
                            "source_path": "data",
                            "schema_version": "evidence_chunks.v1",
                            "rank_by": "score",
                        }
                    },
                },
            ),
        )
    return tools


def _matter_brief() -> dict[str, Any]:
    return {
        "matter": {"matter_id": "matter-1", "cnr_number": "DLHC010001232026"},
        "timeline_highlights": [{"title": "Delay application filed"}],
        "truncated": False,
    }


def _context(
    *,
    query: str = "Generate matter summary",
    matter_brief: dict[str, Any] | None = None,
    filters: dict[str, Any] | None = None,
    max_tool_calls: int = 5,
) -> SimpleNamespace:
    metadata = {}
    if matter_brief is not None:
        metadata["matter_brief"] = matter_brief
    return SimpleNamespace(
        request=SimpleNamespace(
            business_id="biz-123",
            user_id="user-123",
            session_id="sess-123",
            idempotency_key=None,
            query=query,
            filters=filters or {},
            metadata=metadata,
        ),
        context_strategy=ContextStrategyTrace(),
        policy=SimpleNamespace(
            max_tool_calls=max_tool_calls, tool_execution_timeout_seconds=None
        ),
        memory={},
        session_id="sess-123",
        conversation_id="conv-123",
        langchain_config=None,
    )


async def _run_chain(
    *,
    executor: _AuthorityChainToolExecutor,
    tools: list[SimpleNamespace],
    selected_tool: str,
    mcp_context: SimpleNamespace,
    deadline_seconds: float = 10.0,
):
    client = _client(executor)
    return await client.execution._execute_selected_tools(
        tool_calls=[
            {
                "name": selected_tool,
                "args": {"query": mcp_context.request.query},
                "id": "call-selected",
            }
        ],
        tools=tools,
        mcp_context=mcp_context,
        business_id="biz-123",
        deadline=time.monotonic() + deadline_seconds,
    )


@pytest.mark.asyncio
async def test_full_legal_matter_summary_chain_resolves_and_passes_artifacts_between_phases():
    executor = _AuthorityChainToolExecutor()
    context = _context(matter_brief=_matter_brief())

    results, executed, warnings = await _run_chain(
        executor=executor,
        tools=_legal_chain_tools(),
        selected_tool="fixture_researched_matter_brief",
        mcp_context=context,
    )

    assert [warning["code"] for warning in warnings] == ["AUTO_MATERIALIZATION_APPLIED"]
    assert context.context_strategy.actual.auto_inserted_tools == [
        "precedent_research",
        "legal_authority_search",
        "legal_research_query_builder",
    ]
    assert [call["name"] for call in executed] == [
        "legal_research_query_builder",
        "legal_authority_search",
        "precedent_research",
        "fixture_researched_matter_brief",
    ]
    assert [batch["tool_calls"][0]["name"] for batch in executor.calls] == [
        "legal_research_query_builder",
        "legal_authority_search",
        "precedent_research",
        "fixture_researched_matter_brief",
    ]
    assert context.context_strategy.actual.tool_graph_phases == 4
    assert context.context_strategy.actual.artifact_types == [
        "authority_results",
        "legal_research_query",
        "matter_ai_summary",
        "matter_brief",
        "research_results",
    ]

    query_builder_args = executor.calls[0]["tool_calls"][0]["args"]
    authority_args = executor.calls[1]["tool_calls"][0]["args"]
    precedent_args = executor.calls[2]["tool_calls"][0]["args"]
    summary_args = executor.calls[3]["tool_calls"][0]["args"]
    assert query_builder_args["matter_brief"] == _matter_brief()
    assert authority_args["legal_research_query"]["primary_query"].startswith(
        "Section 5"
    )
    assert precedent_args["legal_research_query"]["primary_query"].startswith(
        "Section 5"
    )
    assert (
        precedent_args["authority_results"]["results"][0]["provider"] == "indian_kanoon"
    )
    assert (
        summary_args["research_results"]["key_precedents"][0]["document_id"] == "ik-0"
    )
    assert summary_args["matter_brief"] == _matter_brief()
    assert [message.name for message in results] == [call["name"] for call in executed]


@pytest.mark.asyncio
async def test_zero_authority_results_blocks_downstream_consumers_with_explicit_reasons():
    executor = _AuthorityChainToolExecutor(authority_count=0)
    context = _context(matter_brief=_matter_brief())

    results, _, warnings = await _run_chain(
        executor=executor,
        tools=_legal_chain_tools(),
        selected_tool="fixture_researched_matter_brief",
        mcp_context=context,
    )

    assert [batch["tool_calls"][0]["name"] for batch in executor.calls] == [
        "legal_research_query_builder",
        "legal_authority_search",
    ]
    warning_codes = [warning["code"] for warning in warnings]
    assert "ARTIFACT_INSUFFICIENT" in warning_codes
    assert "TOOL_REQUIRED_ARTIFACT_MISSING" in warning_codes
    assert context.context_strategy.actual.blocked_tools == [
        "precedent_research",
        "fixture_researched_matter_brief",
    ]
    payloads = {message.name: json.loads(message.content) for message in results}
    assert payloads["precedent_research"]["error_code"] == "ARTIFACT_INSUFFICIENT"
    assert payloads["precedent_research"]["missing_artifacts"] == ["authority_results"]
    assert (
        payloads["fixture_researched_matter_brief"]["error_code"]
        == "TOOL_REQUIRED_ARTIFACT_MISSING"
    )
    assert payloads["fixture_researched_matter_brief"]["missing_artifacts"] == [
        "research_results"
    ]


@pytest.mark.asyncio
async def test_empty_key_precedents_blocks_summary_generation_by_nested_item_count_path():
    executor = _AuthorityChainToolExecutor(authority_count=2, key_precedent_count=0)
    context = _context(matter_brief=_matter_brief())

    results, _, warnings = await _run_chain(
        executor=executor,
        tools=_legal_chain_tools(),
        selected_tool="fixture_researched_matter_brief",
        mcp_context=context,
    )

    assert [batch["tool_calls"][0]["name"] for batch in executor.calls] == [
        "legal_research_query_builder",
        "legal_authority_search",
        "precedent_research",
    ]
    assert warnings[-1]["code"] == "ARTIFACT_INSUFFICIENT"
    payloads = {message.name: json.loads(message.content) for message in results}
    assert (
        payloads["fixture_researched_matter_brief"]["error_code"]
        == "ARTIFACT_INSUFFICIENT"
    )
    assert payloads["fixture_researched_matter_brief"]["missing_artifacts"] == [
        "research_results"
    ]
    assert context.context_strategy.actual.blocked_tools == [
        "fixture_researched_matter_brief"
    ]


@pytest.mark.asyncio
async def test_request_metadata_matter_brief_is_seeded_once_and_admitted_to_each_declared_tool():
    executor = _AuthorityChainToolExecutor()
    context = _context(matter_brief=_matter_brief())

    await _run_chain(
        executor=executor,
        tools=_legal_chain_tools(),
        selected_tool="fixture_researched_matter_brief",
        mcp_context=context,
    )

    matter_artifacts = [
        artifact
        for artifact in context.context_strategy.actual.tool_artifacts
        if artifact["artifact_type"] == "matter_brief"
    ]
    matter_admissions = [
        admission
        for admission in context.context_strategy.actual.artifact_admissions
        if admission["artifact_type"] == "matter_brief"
    ]
    assert len(matter_artifacts) == 1
    assert matter_artifacts[0]["producer_tool"] == "request_metadata"
    assert [admission["consumer_tool"] for admission in matter_admissions] == [
        "legal_research_query_builder",
        "fixture_researched_matter_brief",
    ]


@pytest.mark.asyncio
async def test_artifact_chain_deadline_exhaustion_skips_later_phases_without_crashing():
    executor = _AuthorityChainToolExecutor(phase_sleep_seconds=0.25)
    context = _context(matter_brief=_matter_brief())

    results, _, warnings = await _run_chain(
        executor=executor,
        tools=_legal_chain_tools(),
        selected_tool="fixture_researched_matter_brief",
        mcp_context=context,
        deadline_seconds=1.2,
    )

    assert [batch["tool_calls"][0]["name"] for batch in executor.calls] == [
        "legal_research_query_builder"
    ]
    assert [message.name for message in results] == ["legal_research_query_builder"]
    assert any(warning["code"] == "TOOL_EXECUTION_SKIPPED" for warning in warnings)
    assert context.context_strategy.actual.tool_graph_phases == 1


@pytest.mark.asyncio
async def test_required_artifact_cycle_is_detected_and_blocked_instead_of_executed_without_inputs():
    executor = _AuthorityChainToolExecutor()
    client = _client(executor)
    tools = [
        _tool(
            "tool_a",
            {
                "requires": ["artifact_b"],
                "provides": ["artifact_a"],
                "input_contract": {
                    "accepted_context": {
                        "artifact_b": {
                            "target_arg": "artifact_b",
                            "on_insufficient": "block",
                        }
                    }
                },
                "output_artifacts": {
                    "artifact_a": {
                        "source_path": "data",
                        "schema_version": "artifact_a.v1",
                    }
                },
            },
        ),
        _tool(
            "tool_b",
            {
                "requires": ["artifact_a"],
                "provides": ["artifact_b"],
                "input_contract": {
                    "accepted_context": {
                        "artifact_a": {
                            "target_arg": "artifact_a",
                            "on_insufficient": "block",
                        }
                    }
                },
                "output_artifacts": {
                    "artifact_b": {
                        "source_path": "data",
                        "schema_version": "artifact_b.v1",
                    }
                },
            },
        ),
    ]
    context = _context(query="cycle test", max_tool_calls=2)

    results, _, warnings = await client.execution._execute_selected_tools(
        tool_calls=[
            {"name": "tool_a", "args": {"query": "cycle"}, "id": "call-a"},
            {"name": "tool_b", "args": {"query": "cycle"}, "id": "call-b"},
        ],
        tools=tools,
        mcp_context=context,
        business_id="biz-123",
        deadline=time.monotonic() + 5,
    )

    assert executor.calls == []
    assert warnings[0]["code"] == "TOOL_ARTIFACT_GRAPH_CYCLE"
    assert context.context_strategy.actual.blocked_tools == ["tool_a", "tool_b"]
    payloads = {message.name: json.loads(message.content) for message in results}
    assert payloads["tool_a"]["error_code"] == "TOOL_REQUIRED_ARTIFACT_MISSING"
    assert payloads["tool_b"]["error_code"] == "TOOL_REQUIRED_ARTIFACT_MISSING"


@pytest.mark.asyncio
async def test_generic_ask_ai_precedent_research_materializes_authority_chain_without_matter_brief():
    executor = _AuthorityChainToolExecutor()
    context = _context(query="Find precedents on Section 5 Limitation Act")

    results, executed, warnings = await _run_chain(
        executor=executor,
        tools=_legal_chain_tools(),
        selected_tool="precedent_research",
        mcp_context=context,
    )

    assert [warning["code"] for warning in warnings] == ["AUTO_MATERIALIZATION_APPLIED"]
    assert context.context_strategy.actual.auto_inserted_tools == [
        "legal_authority_search",
        "legal_research_query_builder",
    ]
    assert [call["name"] for call in executed] == [
        "legal_research_query_builder",
        "legal_authority_search",
        "precedent_research",
    ]
    assert len(executor.calls) == 3
    assert (
        executor.calls[0]["tool_calls"][0]["args"]["query"]
        == "Find precedents on Section 5 Limitation Act"
    )
    assert "matter_brief" not in executor.calls[0]["tool_calls"][0]["args"]
    precedent_args = executor.calls[2]["tool_calls"][0]["args"]
    assert "matter_brief" not in precedent_args
    assert (
        precedent_args["authority_results"]["results"][0]["provider"] == "indian_kanoon"
    )
    assert [message.name for message in results] == [call["name"] for call in executed]


@pytest.mark.asyncio
async def test_precedent_research_with_project_scope_admits_optional_evidence_and_authority_artifacts():
    executor = _AuthorityChainToolExecutor()
    context = _context(
        query="Find precedents and apply them to the scoped matter documents",
        filters={"project_id": "project-123"},
        max_tool_calls=5,
    )

    results, executed, warnings = await _run_chain(
        executor=executor,
        tools=_legal_chain_tools(include_document_search=True),
        selected_tool="precedent_research",
        mcp_context=context,
    )

    assert [warning["code"] for warning in warnings] == ["AUTO_MATERIALIZATION_APPLIED"]
    assert [call["name"] for call in executed] == [
        "legal_research_query_builder",
        "document_search",
        "legal_authority_search",
        "precedent_research",
    ]
    assert [call["name"] for call in executor.calls[0]["tool_calls"]] == [
        "legal_research_query_builder",
        "document_search",
    ]
    assert executor.calls[0]["tool_calls"][1]["args"]["project_id"] == "project-123"
    assert executor.calls[1]["tool_calls"][0]["name"] == "legal_authority_search"
    precedent_args = executor.calls[2]["tool_calls"][0]["args"]
    assert (
        precedent_args["authority_results"]["results"][0]["provider"] == "indian_kanoon"
    )
    assert precedent_args["legal_research_query"]["primary_query"].startswith(
        "Section 5"
    )
    assert precedent_args["evidence_chunks"][0]["excerpt"].startswith(
        "The selected matter facts"
    )
    assert "matter_brief" not in precedent_args
    assert context.context_strategy.actual.tool_graph_phases == 3
    assert [message.name for message in results] == [call["name"] for call in executed]
