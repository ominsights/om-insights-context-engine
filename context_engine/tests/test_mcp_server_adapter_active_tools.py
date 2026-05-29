import asyncio
from types import SimpleNamespace
import json
import time

import pytest
from langchain_core.messages import ToolMessage

from context_engine.adapters.mcp_server.adapter import MCPServerToolStageAdapter
from context_engine.adapters.mcp_server.execution.execution import ToolExecution
from context_engine.adapters.mcp_server.execution.invoker import ToolInvoker
from context_engine.adapters.mcp_server.materialization.artifact_board import (
	build_artifacts_from_result,
	ToolArtifact,
)
from context_engine.adapters.mcp_server.selection.selection import ToolSelection
from context_engine.evidence.models import EvidenceBudget, EvidencePlan, EvidencePlanNode, EvidenceScope
from context_engine.models.context_strategy import ContextStrategyTrace
from context_engine.models.execution_policy import ExecutionPolicy


class _RecordingToolExecutor:
	def __init__(self):
		self.calls = []

	async def execute(self, tool_calls, tools, **kwargs):
		self.calls.append((tool_calls, kwargs))
		return []


class _EchoToolExecutor:
	def __init__(self):
		self.calls = []

	async def execute(self, tool_calls, tools, **kwargs):
		self.calls.append((tool_calls, kwargs))
		return [
			ToolMessage(
				content=json.dumps({"success": True, "data": {"tool": call["name"]}}),
				tool_call_id=call["id"],
				name=call["name"],
			)
			for call in tool_calls
		]


class _EvidenceGraphToolExecutor:
	def __init__(self):
		self.calls = []

	async def execute(self, tool_calls, tools, **kwargs):
		self.calls.append((tool_calls, kwargs))
		messages = []
		for call in tool_calls:
			if call["name"] == "document_search":
				content = {"success": True, "data": [
					{"content": "The order requires compliance affidavit before next date.", "score": 0.91}
				]}
			else:
				content = {"success": True, "data": {"received_evidence": bool(call.get("args", {}).get("evidence_chunks"))}}
			messages.append(ToolMessage(content=json.dumps(content), tool_call_id=call["id"], name=call["name"]))
		return messages


class _AuthorityGraphToolExecutor:
	def __init__(self, authority_count=1):
		self.calls = []
		self.authority_count = authority_count

	async def execute(self, tool_calls, tools, **kwargs):
		self.calls.append((tool_calls, kwargs))
		messages = []
		for call in tool_calls:
			if call["name"] == "legal_authority_search":
				content = {
					"success": True,
					"data": {
						"results": [
							{"title": f"Authority {index}", "score": 0.9 - index / 10}
							for index in range(self.authority_count)
						]
					},
				}
			else:
				content = {
					"success": True,
					"data": {"received_authorities": bool(call.get("args", {}).get("authority_results"))},
				}
			messages.append(ToolMessage(content=json.dumps(content), tool_call_id=call["id"], name=call["name"]))
		return messages


class _RecoveryToolExecutor:
	def __init__(self):
		self.calls = []

	async def execute(self, tool_calls, tools, **kwargs):
		self.calls.append((tool_calls, kwargs))
		if len(self.calls) == 1:
			return [ToolMessage(content="{}", tool_call_id=tool_calls[0]["id"], name=tool_calls[0]["name"])]
		return [
			ToolMessage(
				content=json.dumps({"success": True, "data": {"answer": "Alternative evidence found"}}),
				tool_call_id=tool_calls[0]["id"],
				name=tool_calls[0]["name"],
			)
		]


class _AlternativeQueryLLM:
	def invoke(self, _messages):
		return SimpleNamespace(content=json.dumps(["alternative payment terms", "invoice timing"]))


class _FailingAlternativeQueryLLM:
	def invoke(self, _messages):
		raise RuntimeError("llm unavailable")


class _SlowToolSelector:
	async def select_tool(self, *args, **kwargs):
		await asyncio.sleep(1)
		return {"selection_message": None, "tool_calls": []}


class _ReturningToolSelector:
	def __init__(self, tool_calls):
		self.tool_calls = tool_calls

	async def select_tool(self, *args, **kwargs):
		return {"selection_message": None, "tool_calls": list(self.tool_calls)}


class _FailingToolSelector:
	async def select_tool(self, *args, **kwargs):
		raise RuntimeError("selector down")


class _FailingEvidencePlanner:
	async def plan(self, **_kwargs):
		raise RuntimeError("planner down")


def test_available_tools_by_identifier_accepts_name_and_slug():
	tool=SimpleNamespace(
		name="Risk Review Tool",
		metadata={"mcp_tool": {"slug": "custom_biz_risk_review_tool"}},
	)

	by_identifier=MCPServerToolStageAdapter._available_tools_by_identifier([tool])

	assert by_identifier["Risk Review Tool"] is tool
	assert by_identifier["custom_biz_risk_review_tool"] is tool


def _client_for_preparation_tests():
	client=object.__new__(MCPServerToolStageAdapter)
	client.retrieval_tool_categories=set()
	client.retrieval_tool_fallbacks=[]
	client.auto_materialization_enabled=True
	client.auto_materialization_max_insertions=2
	client.auto_materialization_allowed_side_effects={"none", "read"}
	client._initialize_delegates()
	return client


def test_adapter_defaults_match_transitive_artifact_chain_policy():
	client=MCPServerToolStageAdapter(
		transport=None,
		language_model_client=None,
		tool_loader=None,
		tool_selector=None,
		tool_executor=None,
	)

	assert client.auto_materialization_max_insertions == 4


def test_adapter_honors_explicit_zero_auto_materialization_cap():
	client=MCPServerToolStageAdapter(
		transport=None,
		language_model_client=None,
		tool_loader=None,
		tool_selector=None,
		tool_executor=None,
		auto_materialization_max_insertions=0,
	)

	assert client.auto_materialization_max_insertions == 0


def test_artifact_token_compaction_preserves_object_artifact_type():
	artifact=ToolArtifact(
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
					{"ref": f"business_on_date:2026-01-{index:02d}", "value_excerpt": "Evidence " * 60}
					for index in range(1, 25)
				]
			},
		},
		schema_version="matter_brief.request.v1",
	)

	admitted, admission=artifact.admit_for(
		consumer_tool="legal_research_query_builder",
		artifact_type="matter_brief",
		contract={"target_arg": "matter_brief", "max_tokens": 300},
	)

	assert admission.truncated is True
	assert isinstance(admitted.payload, dict)
	assert admitted.payload["schema_version"] == "matter_brief.v1"
	assert isinstance(admitted.payload["matter"], dict)


def test_execution_policy_can_extend_mcp_tool_stage_deadline_for_async_workflows():
	client=MCPServerToolStageAdapter(
		transport=None,
		language_model_client=None,
		tool_loader=None,
		tool_selector=None,
		tool_executor=None,
		request_deadline_seconds=20,
	)
	policy=ExecutionPolicy.from_metadata({
		"execution_policy": {
			"max_tool_calls": 5,
			"tool_stage_deadline_seconds": 200,
			"tool_execution_timeout_seconds": 45,
		}
	})

	assert policy.max_tool_calls == 5
	assert policy.tool_stage_deadline_seconds == 200
	assert policy.tool_execution_timeout_seconds == 45
	assert client._deadline_seconds_for_policy(policy) == 120
	assert client._deadline_seconds_for_policy(SimpleNamespace(tool_stage_deadline_seconds=200)) == 120
	assert client._tool_execution_timeout_seconds_for_policy(policy) == 45
	assert client._tool_execution_timeout_seconds_for_policy(SimpleNamespace(tool_execution_timeout_seconds=200)) == 120
	assert client._tool_execution_timeout_seconds_for_policy(None) == 18
	assert client._deadline_seconds_for_policy(None) == 20


def test_select_explicit_tools_accepts_name_slug_and_reports_invalid_identifier():
	client=_client_for_preparation_tests()
	tool=SimpleNamespace(
		name="Risk Review Tool",
		metadata={"mcp_tool": {"slug": "custom_biz_risk_review_tool"}},
	)

	selection_message, tool_calls, warnings=client.selection._select_explicit_tools(
		query="review this risk",
		active_tools=["custom_biz_risk_review_tool", "Risk Review Tool", "missing_tool"],
		tools=[tool],
		business_id="biz-123",
	)

	assert selection_message is None
	assert [call["name"] for call in tool_calls] == ["Risk Review Tool"]
	assert tool_calls[0]["args"] == {"query": "review this risk"}
	assert [warning["code"] for warning in warnings] == ["INVALID_ACTIVE_TOOLS"]


@pytest.mark.asyncio
async def test_evidence_planner_failure_records_explicit_invalid_plan():
	client=_client_for_preparation_tests()
	client.evidence_planner=_FailingEvidencePlanner()
	mcp_context=SimpleNamespace(context_strategy=ContextStrategyTrace())

	warnings=await client._plan_evidence(
		query="summarize selected docs",
		tool_calls=[{"name": "document_analyzer", "args": {}, "id": "call-1"}],
		tools=[],
		mcp_context=mcp_context,
		deadline=time.monotonic() + 10,
	)

	assert mcp_context.evidence_plan.status == "planner_invalid"
	assert mcp_context.context_strategy.actual.evidence_planning_status == "planner_invalid"
	assert warnings[0]["code"] == "EVIDENCE_PLANNER_INVALID"


@pytest.mark.asyncio
async def test_missing_evidence_planner_records_unavailable_plan_instead_of_guessing():
	client=_client_for_preparation_tests()
	client.evidence_planner=None
	mcp_context=SimpleNamespace(context_strategy=ContextStrategyTrace())

	warnings=await client._plan_evidence(
		query="summarize selected docs",
		tool_calls=[{"name": "document_analyzer", "args": {}, "id": "call-1"}],
		tools=[],
		mcp_context=mcp_context,
		deadline=time.monotonic() + 10,
	)

	assert mcp_context.evidence_plan.status == "planner_invalid"
	assert mcp_context.evidence_plan.planning_mode == "planner_unavailable"
	assert mcp_context.context_strategy.actual.evidence_planning_status == "planner_invalid"
	assert warnings[0]["code"] == "EVIDENCE_PLANNER_UNAVAILABLE"


def test_explicit_retrieval_tool_uses_clean_retrieval_query_metadata():
	client=_client_for_preparation_tests()
	tool=SimpleNamespace(
		name="document_search",
		metadata={"mcp_tool": {"category": "search"}},
	)
	request=SimpleNamespace(metadata={"retrieval_query": "What did the court say about costs?"})

	_, tool_calls, warnings=client.selection._select_explicit_tools(
		query="Matter: A v B\nCourt: District Court\n\nLawyer question:\nWhat did the court say about costs?",
		active_tools=["document_search"],
		tools=[tool],
		business_id="biz-123",
		request=request,
	)

	assert warnings == []
	assert tool_calls[0]["args"] == {"query": "What did the court say about costs?"}


def test_explicit_non_retrieval_tool_keeps_full_query_even_with_retrieval_query_metadata():
	client=_client_for_preparation_tests()
	tool=SimpleNamespace(
		name="structured_extractor",
		metadata={"mcp_tool": {"category": "analysis"}},
	)
	request=SimpleNamespace(metadata={"retrieval_query": "short search"})

	_, tool_calls, _=client.selection._select_explicit_tools(
		query="Full extraction prompt with schema",
		active_tools=["structured_extractor"],
		tools=[tool],
		business_id="biz-123",
		request=request,
	)

	assert tool_calls[0]["args"] == {"query": "Full extraction prompt with schema"}


def test_dedupe_identical_tool_calls_collapses_same_name_and_args():
	client=_client_for_preparation_tests()
	tool_calls=[
		{"name": "document_search", "args": {"query": "lease"}, "id": "call-1"},
		{"name": "document_search", "args": {"query": "lease"}, "id": "call-2"},
		{"name": "document_search", "args": {"query": "termination"}, "id": "call-3"},
	]

	deduped=client.preparation._dedupe_identical_tool_calls(tool_calls, business_id="biz-123")

	assert [call["id"] for call in deduped] == ["call-1", "call-3"]


def test_collapse_duplicate_read_only_calls_preserves_first_call_for_auto_selection():
	client=_client_for_preparation_tests()
	tool=SimpleNamespace(name="document_search", metadata={"mcp_tool": {"side_effect": "read"}})
	tool_calls=[
		{"name": "document_search", "args": {"query": "lease"}, "id": "call-1"},
		{"name": "document_search", "args": {"query": "termination"}, "id": "call-2"},
	]

	collapsed=client.preparation._collapse_duplicate_read_only_calls(
		tool_calls,
		tool_by_name={"document_search": tool},
		active_tools=None,
		business_id="biz-123",
	)

	assert [call["id"] for call in collapsed] == ["call-1"]


def test_prepare_tool_calls_caps_before_injecting_document_and_project_filters():
	client=_client_for_preparation_tests()
	tools=[
		SimpleNamespace(
			name="document_search",
			metadata={"mcp_tool": {
				"category": "search",
				"side_effect": "read",
				"input_schema": {"properties": {"query": {}, "document_id": {}, "project_id": {}}},
			}},
		),
		SimpleNamespace(
			name="risk_review",
			metadata={"mcp_tool": {"category": "analysis", "side_effect": "read", "input_schema": {"properties": {}}}},
		),
	]
	tool_by_name={tool.name: tool for tool in tools}
	tool_calls=[
		{"name": "document_search", "args": {"query": "lease"}, "id": "call-1"},
		{"name": "risk_review", "args": {"query": "lease"}, "id": "call-2"},
	]
	policy=SimpleNamespace(max_tool_calls=1)
	mcp_context=SimpleNamespace(context_strategy=None)

	prepared, warnings=client.preparation._prepare_tool_calls(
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
	client=_client_for_preparation_tests()
	client.retrieval_tool_categories={"search"}
	tool=SimpleNamespace(
		name="document_search",
		metadata={"mcp_tool": {
			"category": "search",
			"side_effect": "read",
			"input_schema": {"properties": {"query": {}, "project_id": {}}},
		}},
	)
	mcp_context=SimpleNamespace(
		context_strategy=ContextStrategyTrace(query_type="analytical"),
		request=SimpleNamespace(filters={"project_id": "project-456"}),
		memory={},
	)

	prepared, warnings=client.preparation._prepare_tool_calls(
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
	client=_client_for_preparation_tests()
	client.retrieval_tool_categories={"search"}
	tool=SimpleNamespace(
		name="document_search",
		metadata={"mcp_tool": {
			"category": "search",
			"side_effect": "read",
			"provides": ["evidence_chunks"],
			"contract_role": "evidence_provider",
			"input_schema": {"properties": {"query": {}, "document_ids": {}}},
		}},
	)
	mcp_context=SimpleNamespace(
		context_strategy=ContextStrategyTrace(query_type="factual"),
		request=SimpleNamespace(filters={"document_ids": ["doc-1"]}),
		memory={},
	)

	prepared, warnings=client.preparation._prepare_tool_calls(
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
	client=_client_for_preparation_tests()
	client.retrieval_tool_categories={"search"}
	tool=SimpleNamespace(
		name="document_search",
		metadata={"mcp_tool": {
			"category": "search",
			"side_effect": "read",
			"input_schema": {"properties": {"query": {}, "project_id": {}}},
		}},
	)
	mcp_context=SimpleNamespace(
		context_strategy=ContextStrategyTrace(query_type="analytical"),
		request=SimpleNamespace(filters={"project_id": "project-456"}),
		memory={},
	)

	prepared, warnings=client.preparation._prepare_tool_calls(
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
	hint=ToolSelection._tool_selection_hint(
		ContextStrategyTrace(query_type="factual"),
		["retrieval"],
		evidence_scope_hint=ToolSelection._evidence_scope_hint(
			SimpleNamespace(filters={"document_ids": ["doc-1", "doc-2"], "project_id": "project-1"})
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
	client=_client_for_preparation_tests()
	client.retrieval_tool_categories={"search"}
	tools=[
		SimpleNamespace(
			name="document_search",
			metadata={"mcp_tool": {
				"category": "search",
				"side_effect": "read",
				"input_schema": {"properties": {"query": {}, "document_ids": {}}},
			}},
		),
		SimpleNamespace(
			name="legal_order_obligation_extraction",
			metadata={"mcp_tool": {
				"category": "extraction",
				"side_effect": "read",
				"input_schema": {"properties": {"query": {}, "document_ids": {}}},
			}},
		),
	]
	mcp_context=SimpleNamespace(
		context_strategy=ContextStrategyTrace(query_type="factual"),
		request=SimpleNamespace(filters={"document_ids": ["order-1"]}),
		memory={},
	)

	prepared, warnings=client.preparation._prepare_tool_calls(
		query="What conditions from the CrPC bail order must the client comply with?",
		tool_calls=[{"name": "document_search", "args": {"query": "bail conditions"}, "id": "call-1"}],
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


def test_tool_latency_warnings_align_with_gateway_budget():
	assert ToolExecution._tool_latency_warnings([
		ToolMessage(content=json.dumps({"latency_ms": 24999}), tool_call_id="call-1", name="document_search")
	]) == []

	warning = ToolExecution._tool_latency_warnings([
		ToolMessage(content=json.dumps({"latency_ms": 25000}), tool_call_id="call-1", name="document_search")
	])
	assert warning[0]["severity"] == "warning"

	degraded = ToolExecution._tool_latency_warnings([
		ToolMessage(content=json.dumps({"latency_ms": 30000}), tool_call_id="call-1", name="document_search")
	])
	assert degraded[0]["severity"] == "degraded"


def test_tool_latency_warnings_respect_timeout_class():
	fast_warning = ToolExecution._tool_latency_warnings(
		[ToolMessage(content=json.dumps({"latency_ms": 9000}), tool_call_id="call-1", name="fast_tool")],
		timeout_classes={"fast_tool": "fast"},
	)
	assert fast_warning[0]["severity"] == "warning"
	assert fast_warning[0]["timeout_class"] == "fast"

	standard_degraded = ToolExecution._tool_latency_warnings(
		[ToolMessage(content=json.dumps({"latency_ms": 25000}), tool_call_id="call-2", name="standard_tool")],
		timeout_classes={"standard_tool": "standard"},
	)
	assert standard_degraded[0]["severity"] == "degraded"

	slow_ok = ToolExecution._tool_latency_warnings(
		[ToolMessage(content=json.dumps({"latency_ms": 24999}), tool_call_id="call-3", name="slow_tool")],
		timeout_classes={"slow_tool": "slow"},
	)
	assert slow_ok == []


def test_tool_status_warnings_surface_timeout_and_skip_precondition_blocks():
	warnings = ToolExecution._tool_status_warnings([
		ToolMessage(
			content=json.dumps({
				"success": False,
				"status": "timeout",
				"error_code": "TOOL_EXECUTION_TIMEOUT",
				"message": "Tool 'precedent_research' timed out after 18s",
				"timeout_seconds": 18,
			}),
			tool_call_id="call-1",
			name="precedent_research",
		),
		ToolMessage(
			content=json.dumps({
				"success": False,
				"status": "failed",
				"error_code": "EVIDENCE_SCOPE_REQUIRED",
			}),
			tool_call_id="call-2",
			name="document_search",
		),
	])

	assert warnings == [{
		"code": "TOOL_EXECUTION_TIMEOUT",
		"message": "Tool 'precedent_research' timed out after 18s",
		"stage": "tool_execution",
		"severity": "degraded",
		"tool_name": "precedent_research",
		"timeout_seconds": 18,
	}]


def test_tool_invoker_failure_content_is_structured():
	payload = json.loads(ToolInvoker._tool_failure_content(
		tool_name="precedent_research",
		status="timeout",
		error_code="TOOL_EXECUTION_TIMEOUT",
		message="timed out",
		timeout_seconds=18.0,
	))

	assert payload == {
		"success": False,
		"status": "timeout",
		"error_code": "TOOL_EXECUTION_TIMEOUT",
		"message": "timed out",
		"tool_name": "precedent_research",
		"timeout_seconds": 18.0,
	}


@pytest.mark.asyncio
async def test_select_tools_uses_llm_selector_for_scoped_fact_lookup():
	client=_client_for_preparation_tests()
	client.retrieval_tool_categories={"search"}
	client.tool_selector=_ReturningToolSelector([
		{"name": "document_search", "args": {"query": "payment terms"}, "id": "selector-1"}
	])
	client.tool_selection_timeout_seconds=1.0
	tool=SimpleNamespace(
		name="document_search",
		metadata={"mcp_tool": {
			"category": "search",
			"side_effect": "read",
			"provides": ["evidence_chunks"],
			"contract_role": "evidence_provider",
			"input_schema": {"properties": {"query": {}, "document_ids": {}}},
		}},
	)
	mcp_context=SimpleNamespace(
		history=[],
		summary_memory="",
		langchain_config=None,
		session_id="session-1",
		conversation_id="conversation-1",
		request=SimpleNamespace(filters={"document_ids": ["doc-1"]}),
		memory={},
	)

	_, tool_calls, warnings=await client.selection._select_tools_with_llm(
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
	client=_client_for_preparation_tests()
	client.retrieval_tool_categories={"search"}
	client.tool_selector=_SlowToolSelector()
	client.tool_selection_timeout_seconds=0.01
	tool=SimpleNamespace(
		name="document_search",
		metadata={"mcp_tool": {
			"category": "search",
			"side_effect": "read",
			"input_schema": {"properties": {"query": {}, "document_ids": {}}},
		}},
	)
	mcp_context=SimpleNamespace(
		history=[],
		summary_memory="",
		langchain_config=None,
		session_id="session-1",
		conversation_id="conversation-1",
		request=SimpleNamespace(filters={"document_ids": ["doc-1"]}),
		memory={},
	)

	_, tool_calls, warnings=await client.selection._select_tools_with_llm(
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


def test_prepare_tool_calls_hydrates_and_coerces_template_enum_args():
	client=_client_for_preparation_tests()
	tool=SimpleNamespace(
		name="document_analyzer",
		metadata={"mcp_tool": {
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
		}},
	)

	prepared, warnings=client.preparation._prepare_tool_calls(
		query="What do we need before the next hearing?",
		tool_calls=[{
			"name": "document_analyzer",
			"args": {"analysis_type": "readiness", "max_length": "extended"},
			"id": "call-1",
		}],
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
	client=_client_for_preparation_tests()
	tool=SimpleNamespace(
		name="document_analyzer",
		metadata={"mcp_tool": {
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
		}},
	)

	prepared, warnings=client.preparation._prepare_tool_calls(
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


def test_preferred_categories_are_scope_aware_and_include_research():
	client=_client_for_preparation_tests()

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
	) == ["generation", "research", "analysis", "lookup", "retrieval", "search", "extraction"]


def test_tool_category_ranking_prefers_research_before_document_retrieval_when_unscoped():
	client=_client_for_preparation_tests()
	tools=[
		SimpleNamespace(name="document_search", metadata={"mcp_tool": {"category": "retrieval"}}),
		SimpleNamespace(name="order_extraction", metadata={"mcp_tool": {"category": "extraction"}}),
		SimpleNamespace(name="risk_analyzer", metadata={"mcp_tool": {"category": "analysis"}}),
		SimpleNamespace(name="precedent_research", metadata={"mcp_tool": {"category": "research"}}),
	]
	preferred=client.selection._preferred_categories_for_strategy(ContextStrategyTrace(query_type="factual"))

	ranked=client.selection._rank_tools_for_strategy(tools, preferred)

	assert [tool.name for tool in ranked] == [
		"precedent_research",
		"risk_analyzer",
		"document_search",
		"order_extraction",
	]


def test_tool_category_ranking_prefers_document_retrieval_when_scope_is_concrete():
	client=_client_for_preparation_tests()
	tools=[
		SimpleNamespace(name="precedent_research", metadata={"mcp_tool": {"category": "research"}}),
		SimpleNamespace(name="risk_analyzer", metadata={"mcp_tool": {"category": "analysis"}}),
		SimpleNamespace(name="document_search", metadata={"mcp_tool": {"category": "retrieval"}}),
		SimpleNamespace(name="order_extraction", metadata={"mcp_tool": {"category": "extraction"}}),
	]
	preferred=client.selection._preferred_categories_for_strategy(
		ContextStrategyTrace(query_type="factual", is_document_scoped=True),
		request=SimpleNamespace(filters={"document_id": "doc-1"}),
	)

	ranked=client.selection._rank_tools_for_strategy(tools, preferred)

	assert [tool.name for tool in ranked] == [
		"document_search",
		"risk_analyzer",
		"order_extraction",
		"precedent_research",
	]


def test_result_budget_hints_respect_tool_schema_maximum():
	client=_client_for_preparation_tests()
	client.retrieval_tool_categories={"search"}
	tool=SimpleNamespace(
		name="retrieval_tool",
		metadata={"mcp_tool": {
			"category": "search",
			"side_effect": "read",
			"input_schema": {
				"properties": {
					"query": {"type": "string"},
					"limit": {"type": "integer", "minimum": 1, "maximum": 25},
				}
			},
		}},
	)
	tool_calls=[{"name": "retrieval_tool", "args": {"query": "find evidence"}, "id": "call-1"}]
	mcp_context=SimpleNamespace(
		context_strategy=ContextStrategyTrace(planned={"evidence_budget_pct": 0.95}),
		request=SimpleNamespace(metadata={"effective_token_budget": 100000}),
	)

	client.preparation._apply_result_budget_hints(tool_calls, [tool], mcp_context)

	assert tool_calls[0]["args"]["limit"] == 25


def test_prepare_tool_calls_does_not_inject_request_filters_into_undeclared_schema():
	client=_client_for_preparation_tests()
	tool=SimpleNamespace(
		name="generic_analysis",
		metadata={"mcp_tool": {
			"category": "analysis",
			"side_effect": "read",
			"input_schema": {"properties": {"query": {}}},
		}},
	)

	prepared, warnings=client.preparation._prepare_tool_calls(
		query="analyze this",
		tool_calls=[{"name": "generic_analysis", "args": {"query": "analyze this"}, "id": "call-1"}],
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


def test_prepare_tool_calls_does_not_treat_filename_provenance_as_scope():
	client=_client_for_preparation_tests()
	tool=SimpleNamespace(
		name="document_search",
		metadata={"mcp_tool": {
			"category": "search",
			"side_effect": "read",
			"input_schema": {"properties": {"query": {}, "document_ids": {}}},
		}},
	)
	mcp_context=SimpleNamespace(
		context_strategy=None,
		request=SimpleNamespace(
			document_filenames=["General Packet.pdf", "Evidence Notes.txt", "General Packet.pdf"],
			metadata={"document_scope_origin": "explicit_user_selection"},
		),
		memory={},
	)

	prepared, warnings=client.preparation._prepare_tool_calls(
		query="summarize my docs",
		tool_calls=[{"name": "document_search", "args": {"query": "summarize my docs"}, "id": "call-1"}],
		tools=[tool],
		tool_by_name={"document_search": tool},
		active_tools=None,
		request_filters={},
		policy=None,
		context_strategy=None,
		mcp_context=mcp_context,
		business_id="biz-123",
	)

	assert warnings == []
	assert "document_ids" not in prepared[0]["args"]


def test_prepare_tool_calls_allows_workspace_search_intent():
	client=_client_for_preparation_tests()
	tool=SimpleNamespace(
		name="document_search",
		metadata={"mcp_tool": {
			"category": "search",
			"side_effect": "read",
			"provides": ["evidence_chunks"],
			"contract_role": "evidence_provider",
			"input_schema": {"properties": {"query": {}, "document_ids": {}}},
		}},
	)
	mcp_context=SimpleNamespace(
		context_strategy=ContextStrategyTrace(query_type="factual"),
		request=SimpleNamespace(filters={}, metadata={"scope_mode": "workspace_search", "workspace_search_intent": True}),
		memory={},
	)

	prepared, warnings=client.preparation._prepare_tool_calls(
		query="search all workspace documents for limitation periods",
		tool_calls=[{"name": "document_search", "args": {"query": "limitation periods"}, "id": "call-1"}],
		tools=[tool],
		tool_by_name={"document_search": tool},
		active_tools=None,
		request_filters={},
		policy=None,
		context_strategy=mcp_context.context_strategy,
		mcp_context=mcp_context,
		business_id="biz-123",
	)

	assert warnings == []
	assert [call["name"] for call in prepared] == ["document_search"]
	assert mcp_context.context_strategy.actual.broad_document_search_allowed is True


def test_prepare_tool_calls_empty_record_never_falls_back_to_broad_search():
	client=_client_for_preparation_tests()
	tool=SimpleNamespace(
		name="document_search",
		metadata={"mcp_tool": {
			"category": "search",
			"side_effect": "read",
			"provides": ["evidence_chunks"],
			"contract_role": "evidence_provider",
			"input_schema": {"properties": {"query": {}, "document_ids": {}}},
		}},
	)
	mcp_context=SimpleNamespace(
		context_strategy=ContextStrategyTrace(query_type="factual"),
		request=SimpleNamespace(filters={"document_ids": []}, metadata={"scope_mode": "empty_record"}),
		memory={},
	)

	prepared, warnings=client.preparation._prepare_tool_calls(
		query="summarize this record",
		tool_calls=[{"name": "document_search", "args": {"query": "summarize this record"}, "id": "call-1"}],
		tools=[tool],
		tool_by_name={"document_search": tool},
		active_tools=["document_search"],
		request_filters={"document_ids": []},
		policy=None,
		context_strategy=mcp_context.context_strategy,
		mcp_context=mcp_context,
		business_id="biz-123",
	)

	assert prepared == []
	assert warnings[0]["code"] == "RECORD_SCOPE_EMPTY"
	assert "document_search" in mcp_context.context_strategy.actual.blocked_tools


def test_prepare_tool_calls_does_not_inject_passive_uploaded_document_inventory():
	client=_client_for_preparation_tests()
	tool=SimpleNamespace(
		name="document_search",
		metadata={"mcp_tool": {
			"category": "search",
			"side_effect": "read",
			"provides": ["evidence_chunks"],
			"contract_role": "evidence_provider",
			"input_schema": {"properties": {"query": {}, "document_ids": {}}},
		}},
	)
	mcp_context=SimpleNamespace(
		context_strategy=None,
		request=SimpleNamespace(document_filenames=["Passive Inventory.pdf"], metadata={}),
		memory={},
	)

	prepared, warnings=client.preparation._prepare_tool_calls(
		query="what is the law on delay condonation?",
		tool_calls=[{"name": "document_search", "args": {"query": "what is the law on delay condonation?"}, "id": "call-1"}],
		tools=[tool],
		tool_by_name={"document_search": tool},
		active_tools=None,
		request_filters={},
		policy=None,
		context_strategy=None,
		mcp_context=mcp_context,
		business_id="biz-123",
	)

	assert prepared == []
	assert warnings[0]["code"] == "BROAD_DOCUMENT_SEARCH_NOT_REQUESTED"


def test_prepare_tool_calls_preserves_metadata_artifact_consumer_for_multi_document_overview():
	client=_client_for_preparation_tests()
	client.retrieval_tool_categories={"search"}
	tools=[
		SimpleNamespace(
			name="evidence_finder",
			metadata={"mcp_tool": {
				"category": "search",
				"side_effect": "read",
				"provides": ["evidence_chunks"],
				"contract_role": "evidence_provider",
				"input_schema": {"properties": {"query": {}, "document_ids": {}}},
			}},
		),
		SimpleNamespace(
			name="document_analyzer",
			metadata={"mcp_tool": {
				"category": "analysis",
				"side_effect": "read",
				"requires": ["evidence_chunks"],
				"input_schema": {"properties": {"query": {}, "document_id": {}}},
			}},
		),
	]
	mcp_context=SimpleNamespace(
		context_strategy=None,
		request=SimpleNamespace(
			filters={"document_ids": ["doc-a", "doc-b", "doc-c"]},
			document_filenames=["General A.pdf", "General B.pdf", "Project Scope.txt"],
			metadata={"document_scope_origin": "explicit_user_selection"},
		),
		memory={},
	)

	prepared, warnings=client.preparation._prepare_tool_calls(
		query="I also have other docs can you summarize them as well",
		tool_calls=[
			{"name": "document_analyzer", "args": {"query": "summarize General A.pdf"}, "id": "call-1"},
			{"name": "document_analyzer", "args": {"query": "summarize General B.pdf"}, "id": "call-2"},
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
	client=_client_for_preparation_tests()
	client.retrieval_tool_categories={"search"}
	tools=[
		SimpleNamespace(
			name="evidence_finder",
			metadata={"mcp_tool": {
				"category": "search",
				"side_effect": "read",
				"provides": ["evidence_chunks"],
				"contract_role": "evidence_provider",
				"input_schema": {"properties": {"query": {}, "document_ids": {}}},
			}},
		),
		SimpleNamespace(
			name="general_summarizer",
			metadata={"mcp_tool": {
				"category": "analysis",
				"side_effect": "read",
				"input_schema": {"properties": {"query": {}}},
			}},
		),
	]
	mcp_context=SimpleNamespace(
		context_strategy=None,
		request=SimpleNamespace(
			filters={"document_ids": ["doc-a", "doc-b", "doc-c"]},
			document_filenames=["General A.pdf", "General B.pdf", "Project Scope.txt"],
			metadata={"document_scope_origin": "explicit_user_selection"},
		),
		memory={},
	)

	prepared, warnings=client.preparation._prepare_tool_calls(
		query="I also have other docs can you summarize them as well",
		tool_calls=[
			{"name": "general_summarizer", "args": {"query": "summarize all selected docs"}, "id": "call-1"},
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
	assert prepared[0]["args"]["query"] == "I also have other docs can you summarize them as well"
	assert prepared[0]["args"]["document_ids"] == ["doc-a", "doc-b", "doc-c"]


def test_prepare_tool_calls_does_not_inject_document_ids_into_undeclared_schema():
	client=_client_for_preparation_tests()
	client.retrieval_tool_categories={"search"}
	tool=SimpleNamespace(
		name="retrieval_without_scope",
		metadata={"mcp_tool": {
			"category": "search",
			"side_effect": "read",
			"provides": ["evidence_chunks"],
			"input_schema": {"properties": {"query": {}}},
		}},
	)
	mcp_context=SimpleNamespace(
		context_strategy=None,
		request=SimpleNamespace(
			document_filenames=["A.pdf", "B.pdf"],
			metadata={"document_scope_origin": "explicit_user_selection"},
		),
		memory={},
	)

	prepared, warnings=client.preparation._prepare_tool_calls(
		query="summarize these docs",
		tool_calls=[{"name": "retrieval_without_scope", "args": {"query": "summarize these docs"}, "id": "call-1"}],
		tools=[tool],
		tool_by_name={tool.name: tool},
		active_tools=None,
		request_filters={},
		policy=None,
		context_strategy=None,
		mcp_context=mcp_context,
		business_id="biz-123",
	)

	assert warnings == []
	assert "document_ids" not in prepared[0]["args"]


def test_prepare_tool_calls_injects_single_document_id_only_when_declared():
	client=_client_for_preparation_tests()
	tool=SimpleNamespace(
		name="single_doc_tool",
		metadata={"mcp_tool": {
			"category": "analysis",
			"side_effect": "read",
			"input_schema": {"properties": {"query": {}, "document_id": {}}},
		}},
	)
	mcp_context=SimpleNamespace(
		context_strategy=None,
		request=SimpleNamespace(
			filters={"document_id": "doc-only"},
			document_filenames=["Only.pdf"],
			metadata={"document_scope_origin": "explicit_user_selection"},
		),
		memory={},
	)

	prepared, warnings=client.preparation._prepare_tool_calls(
		query="summarize this file",
		tool_calls=[{"name": "single_doc_tool", "args": {"query": "summarize this file"}, "id": "call-1"}],
		tools=[tool],
		tool_by_name={tool.name: tool},
		active_tools=None,
		request_filters={"document_id": "doc-only"},
		policy=None,
		context_strategy=None,
		mcp_context=mcp_context,
		business_id="biz-123",
	)

	assert warnings == []
	assert prepared[0]["args"]["document_id"] == "doc-only"


def test_prepare_tool_calls_trusted_document_ids_remove_selector_document_id():
	client=_client_for_preparation_tests()
	tool=SimpleNamespace(
		name="document_search",
		metadata={"mcp_tool": {
			"category": "search",
			"side_effect": "read",
			"input_schema": {"properties": {"query": {}, "document_id": {}, "document_ids": {}}},
		}},
	)

	prepared, warnings=client.preparation._prepare_tool_calls(
		query="Compare clauses across selected agreements",
		tool_calls=[{
			"name": "document_search",
			"args": {"query": "Compare clauses", "document_id": "selector-guessed-doc"},
			"id": "call-1",
		}],
		tools=[tool],
		tool_by_name={tool.name: tool},
		active_tools=None,
		request_filters={"document_ids": ["doc-1", "doc-2"]},
		policy=None,
		context_strategy=None,
		mcp_context=SimpleNamespace(context_strategy=None),
		business_id="biz-123",
	)

	assert warnings == []
	assert prepared[0]["args"]["document_ids"] == ["doc-1", "doc-2"]
	assert "document_id" not in prepared[0]["args"]


@pytest.mark.asyncio
async def test_select_tool_calls_skips_conversational_queries_without_llm_selection():
	client=_client_for_preparation_tests()

	selection_message, tool_calls, generic_help_query, warnings=await client.selection._select_tool_calls(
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
	client=_client_for_preparation_tests()
	tool=SimpleNamespace(
		name="manual_only_tool",
		metadata={"mcp_tool": {"selection_visibility": "explicit_only"}},
	)

	selection_message, tool_calls, warnings=await client.selection._select_tools_with_llm(
		query="analyze this",
		tools=[tool],
		mcp_context=SimpleNamespace(history=[], summary_memory="", langchain_config=None, session_id="sess-123", conversation_id="conv-123"),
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
	client=_client_for_preparation_tests()
	client.tool_selection_timeout_seconds=5.0
	client.tool_selector=_SlowToolSelector()
	tool=SimpleNamespace(
		name="search_tool",
		metadata={"mcp_tool": {"selection_visibility": "auto_selectable"}},
	)

	selection_message, tool_calls, warnings=await client.selection._select_tools_with_llm(
		query="analyze this",
		tools=[tool],
		mcp_context=SimpleNamespace(history=[], summary_memory="", langchain_config=None, session_id="sess-123", conversation_id="conv-123"),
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
	client=_client_for_preparation_tests()
	client.tool_selection_timeout_seconds=0.01
	client.tool_selector=_SlowToolSelector()
	tool=SimpleNamespace(
		name="search_tool",
		metadata={"mcp_tool": {"selection_visibility": "auto_selectable"}},
	)

	selection_message, tool_calls, warnings=await client.selection._select_tools_with_llm(
		query="analyze this",
		tools=[tool],
		mcp_context=SimpleNamespace(history=[], summary_memory="", langchain_config=None, session_id="sess-123", conversation_id="conv-123"),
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
	client=_client_for_preparation_tests()
	client.tool_selection_timeout_seconds=5.0
	client.tool_selector=_FailingToolSelector()
	tool=SimpleNamespace(
		name="search_tool",
		metadata={"mcp_tool": {"selection_visibility": "auto_selectable"}},
	)

	selection_message, tool_calls, warnings=await client.selection._select_tools_with_llm(
		query="analyze this",
		tools=[tool],
		mcp_context=SimpleNamespace(history=[], summary_memory="", langchain_config=None, session_id="sess-123", conversation_id="conv-123"),
		request=SimpleNamespace(document_filenames=[]),
		business_id="biz-123",
		domain="all",
		deadline=time.monotonic() + 10,
		context_strategy=SimpleNamespace(query_type="analytical"),
	)

	assert selection_message is None
	assert tool_calls == []
	assert [warning["code"] for warning in warnings] == ["TOOL_SELECTION_FAILED"]


def test_auto_materialization_base_args_uses_active_document_focus():
	client=_client_for_preparation_tests()
	mcp_context=SimpleNamespace(
		request=SimpleNamespace(query="summarize payment impact", filters={}),
		memory={
			"active_focus": {
				"focus_type": "document",
				"document_id": "doc-active-123",
				"document_filename": "02_Vendor_Services_Agreement_and_Change_Orders.docx",
			}
		},
	)

	args=client.materialization._auto_materialization_base_args(mcp_context, [])

	assert args["query"] == "summarize payment impact"
	assert args["document_id"] == "doc-active-123"


def test_auto_materialization_base_args_does_not_treat_focus_filename_as_scope():
	client=_client_for_preparation_tests()
	mcp_context=SimpleNamespace(
		request=SimpleNamespace(query="summarize payment impact", filters={}),
		memory={
			"active_focus": {
				"focus_type": "document",
				"document_filename": "02_Vendor_Services_Agreement_and_Change_Orders.docx",
			}
		},
	)

	args=client.materialization._auto_materialization_base_args(mcp_context, [])

	assert args == {"query": "summarize payment impact"}


def test_auto_materialization_base_args_uses_concrete_document_list_filter_for_provider():
	client=_client_for_preparation_tests()
	client.retrieval_tool_categories={"search"}
	provider=SimpleNamespace(
		name="document_search",
		metadata={"mcp_tool": {
			"category": "search",
			"provides": ["evidence_chunks"],
			"input_schema": {"properties": {"query": {}, "document_ids": {}}},
		}},
	)
	mcp_context=SimpleNamespace(
		request=SimpleNamespace(
			query="summarize the other docs",
			filters={"document_ids": ["doc-a", "doc-b"]},
			document_filenames=["General A.pdf", "General B.pdf"],
			metadata={"document_scope_origin": "explicit_user_selection"},
		),
			memory={},
		)

	args=client.materialization._auto_materialization_base_args(mcp_context, [], provider)

	assert args["query"] == "summarize the other docs"
	assert args["document_ids"] == ["doc-a", "doc-b"]


def test_auto_materialization_scope_values_do_not_mix_document_labels_with_ids():
	client=_client_for_preparation_tests()
	mcp_context=SimpleNamespace(
		request=SimpleNamespace(
			query="summarize selected file",
			filters={"document_id": "doc-123"},
			document_filenames=["Selected Contract.pdf"],
			metadata={"document_scope_origin": "selected_document"},
		),
		memory={},
	)

	assert client.materialization._request_document_scope_values(mcp_context) == ["doc-123"]


def test_optional_evidence_tool_does_not_materialize_without_trusted_scope():
	client=_client_for_preparation_tests()
	provider=SimpleNamespace(
		name="document_search",
		metadata={"mcp_tool": {
			"category": "search",
			"side_effect": "read",
			"provides": ["evidence_chunks"],
			"input_schema": {"properties": {"query": {}, "document_ids": {}}},
		}},
	)
	consumer=SimpleNamespace(
		name="research_tool",
		metadata={"mcp_tool": {
			"category": "research",
			"side_effect": "read",
			"requires": [],
			"input_contract": {"accepted_context": {
				"evidence_chunks": {"mode": "optional_when_scoped", "target_arg": "evidence_chunks"}
			}},
			"input_schema": {"properties": {"query": {}}},
		}},
	)
	tool_calls=[{"name": "research_tool", "args": {"query": "general research question"}, "id": "call-1"}]
	mcp_context=SimpleNamespace(request=SimpleNamespace(query="general research question", filters={}, metadata={}), policy=None)

	updated, inserted, warnings=client.materialization._auto_materialize_missing_providers(
		tool_calls, [provider, consumer], {"document_search": provider, "research_tool": consumer}, mcp_context)

	assert updated == tool_calls
	assert inserted == []
	assert [warning["code"] for warning in warnings] == []


def test_auto_materialization_resolves_transitive_artifact_chain_before_execution():
	client=_client_for_preparation_tests()
	client.auto_materialization_max_insertions = 4
	query_builder=SimpleNamespace(
		name="legal_research_query_builder",
		metadata={"mcp_tool": {
			"side_effect": "read",
			"provides": ["legal_research_query"],
			"input_schema": {"properties": {"query": {}, "matter_brief": {}}},
		}},
	)
	authority_search=SimpleNamespace(
		name="legal_authority_search",
		metadata={"mcp_tool": {
			"side_effect": "read",
			"requires": ["legal_research_query"],
			"provides": ["authority_results"],
			"input_schema": {"properties": {"legal_research_query": {}}},
		}},
	)
	precedent=SimpleNamespace(
		name="precedent_research",
		metadata={"mcp_tool": {
			"side_effect": "read",
			"requires": ["legal_research_query", "authority_results"],
			"provides": ["research_results"],
			"input_schema": {"properties": {"legal_research_query": {}, "authority_results": {}}},
		}},
	)
	summary=SimpleNamespace(
		name="fixture_researched_matter_brief",
		metadata={"mcp_tool": {
			"side_effect": "read",
			"requires": ["research_results"],
			"input_schema": {"properties": {"research_results": {}}},
		}},
	)
	tools=[query_builder, authority_search, precedent, summary]
	tool_by_name={tool.name: tool for tool in tools}
	tool_calls=[{"name": "fixture_researched_matter_brief", "args": {"query": "summarize matter"}, "id": "call-final"}]
	mcp_context=SimpleNamespace(
		request=SimpleNamespace(query="summarize matter", filters={}, metadata={}),
		policy=SimpleNamespace(max_tool_calls=5),
		memory={},
	)

	updated, inserted, warnings=client.materialization._auto_materialize_missing_providers(
		tool_calls, tools, tool_by_name, mcp_context)

	assert inserted == ["precedent_research", "legal_authority_search", "legal_research_query_builder"]
	assert [call["name"] for call in updated] == [
		"legal_research_query_builder",
		"legal_authority_search",
		"precedent_research",
		"fixture_researched_matter_brief",
	]
	assert [warning["code"] for warning in warnings] == ["AUTO_MATERIALIZATION_APPLIED"]


def test_policy_allowed_tools_keeps_transitive_artifact_providers():
	client=_client_for_preparation_tests()
	query_builder=SimpleNamespace(
		name="legal_research_query_builder",
		metadata={"mcp_tool": {
			"side_effect": "read",
			"selection_visibility": "query_scoped",
			"provides": ["legal_research_query"],
		}},
	)
	authority_search=SimpleNamespace(
		name="legal_authority_search",
		metadata={"mcp_tool": {
			"side_effect": "read",
			"selection_visibility": "query_scoped",
			"requires": ["legal_research_query"],
			"provides": ["authority_results"],
		}},
	)
	precedent=SimpleNamespace(
		name="precedent_research",
		metadata={"mcp_tool": {
			"side_effect": "read",
			"requires": ["legal_research_query", "authority_results"],
			"provides": ["research_results"],
		}},
	)
	summary=SimpleNamespace(
		name="fixture_researched_matter_brief",
		metadata={"mcp_tool": {
			"side_effect": "read",
			"selection_visibility": "explicit_only",
			"requires": ["research_results"],
		}},
	)
	tools=[query_builder, authority_search, precedent, summary]
	policy=SimpleNamespace(allowed_tools=["fixture_researched_matter_brief"], blocked_tools=None)

	filtered=client.discovery._filter_tools_by_policy(tools, policy)

	assert {tool.name for tool in filtered} == {
		"legal_research_query_builder",
		"legal_authority_search",
		"precedent_research",
		"fixture_researched_matter_brief",
	}


def test_policy_allowed_tools_keeps_safe_optional_context_providers_available():
	client=_client_for_preparation_tests()
	document_search=SimpleNamespace(
		name="document_search",
		metadata={"mcp_tool": {
			"side_effect": "read",
			"selection_visibility": "auto_selectable",
			"provides": ["evidence_chunks"],
		}},
	)
	enrichment=SimpleNamespace(
		name="fixture_matter_brief_refresh",
		metadata={"mcp_tool": {
			"side_effect": "read",
			"selection_visibility": "explicit_only",
			"input_contract": {"accepted_context": {
				"evidence_chunks": {"mode": "optional_when_scoped", "target_arg": "evidence_chunks"}
			}},
		}},
	)
	unrelated=SimpleNamespace(
		name="legal_risk_analyzer",
		metadata={"mcp_tool": {"side_effect": "read", "provides": ["risk_results"]}},
	)
	policy=SimpleNamespace(allowed_tools=["fixture_matter_brief_refresh"], blocked_tools=None)

	filtered=client.discovery._filter_tools_by_policy([document_search, enrichment, unrelated], policy)

	assert {tool.name for tool in filtered} == {"document_search", "fixture_matter_brief_refresh"}


def test_template_tool_artifact_source_paths_match_structured_result_contract():
	result={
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
	contracts=[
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
		artifacts=build_artifacts_from_result(
			tool_name=tool_name,
			tool_metadata=metadata,
			result_content=json.dumps(result),
		)

		assert len(artifacts) == 1
		assert artifacts[0].artifact_type == artifact_type
		assert expected_key in artifacts[0].payload


@pytest.mark.asyncio
async def test_request_metadata_context_artifact_injects_into_declared_tool_arg():
	client=_client_for_preparation_tests()
	client.tool_execution_timeout_seconds=5.0
	client.tool_executor=_EchoToolExecutor()
	tool=SimpleNamespace(
		name="legal_research_query_builder",
		metadata={"mcp_tool": {
			"input_contract": {"accepted_context": {
				"matter_brief": {
					"source": "request_metadata",
					"target_arg": "matter_brief",
					"required": True,
				}
			}},
			"input_schema": {"properties": {"query": {}, "matter_brief": {}}},
		}},
	)
	matter_brief={"matter_id": "matter-1", "facts": ["Specific performance dispute"]}
	mcp_context=SimpleNamespace(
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
		tool_calls=[{"name": "legal_research_query_builder", "args": {"query": "build research query"}, "id": "call-1"}],
		tools=[tool],
		mcp_context=mcp_context,
		business_id="biz-123",
		deadline=time.monotonic() + 10,
	)

	executed_call=client.tool_executor.calls[0][0][0]
	assert executed_call["args"]["matter_brief"] == matter_brief
	assert executed_call["args"]["_artifact_context_meta"]["matter_brief"]["producer_tool"] == "request_metadata"


@pytest.mark.asyncio
async def test_request_metadata_matter_source_packet_injects_generically():
	client=_client_for_preparation_tests()
	client.tool_execution_timeout_seconds=5.0
	client.tool_executor=_EchoToolExecutor()
	tool=SimpleNamespace(
		name="fixture_matter_brief_refresh",
		metadata={"mcp_tool": {
			"input_contract": {"accepted_context": {
				"matter_source_packet": {
					"source": "request_metadata",
					"target_arg": "matter_source_packet",
					"required": True,
				}
			}},
			"input_schema": {"properties": {"query": {}, "matter_source_packet": {}}},
		}},
	)
	packet={"schema_version": "matter_source_packet.v1", "matter_id": "matter-1"}
	mcp_context=SimpleNamespace(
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
		tool_calls=[{"name": "fixture_matter_brief_refresh", "args": {"query": "enrich summary"}, "id": "call-1"}],
		tools=[tool],
		mcp_context=mcp_context,
		business_id="biz-123",
		deadline=time.monotonic() + 10,
	)

	executed_call=client.tool_executor.calls[0][0][0]
	assert executed_call["args"]["matter_source_packet"] == packet
	assert executed_call["args"]["_artifact_context_meta"]["matter_source_packet"]["producer_tool"] == "request_metadata"


@pytest.mark.asyncio
async def test_required_request_metadata_context_artifact_blocks_when_missing():
	client=_client_for_preparation_tests()
	client.tool_execution_timeout_seconds=5.0
	client.tool_executor=_RecordingToolExecutor()
	tool=SimpleNamespace(
		name="legal_research_query_builder",
		metadata={"mcp_tool": {
			"input_contract": {"accepted_context": {
				"matter_brief": {
					"source": "request_metadata",
					"target_arg": "matter_brief",
					"required": True,
				}
			}},
			"input_schema": {"properties": {"query": {}, "matter_brief": {}}},
		}},
	)
	mcp_context=SimpleNamespace(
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

	results, _, warnings=await client.execution._execute_selected_tools(
		tool_calls=[{"name": "legal_research_query_builder", "args": {"query": "build research query"}, "id": "call-1"}],
		tools=[tool],
		mcp_context=mcp_context,
		business_id="biz-123",
		deadline=time.monotonic() + 10,
	)

	assert client.tool_executor.calls == []
	assert warnings[-1]["code"] == "TOOL_REQUIRED_ARTIFACT_MISSING"
	payload=json.loads(results[0].content)
	assert payload["missing_artifacts"] == ["matter_brief"]


@pytest.mark.asyncio
async def test_required_non_evidence_artifact_min_items_blocks_consumer_when_insufficient():
	client=_client_for_preparation_tests()
	client.tool_execution_timeout_seconds=5.0
	client.tool_executor=_AuthorityGraphToolExecutor(authority_count=1)
	provider=SimpleNamespace(
		name="legal_authority_search",
		metadata={"mcp_tool": {
			"provides": ["authority_results"],
			"output_artifacts": {
				"authority_results": {"source_path": "data", "schema_version": "authority_results.v1"}
			},
			"input_schema": {"properties": {"legal_research_query": {}}},
		}},
	)
	consumer=SimpleNamespace(
		name="precedent_research",
		metadata={"mcp_tool": {
			"requires": ["authority_results"],
			"input_contract": {"accepted_context": {
				"authority_results": {
					"target_arg": "authority_results",
					"min_items": 2,
					"item_count_path": "results",
					"on_insufficient": "block",
				}
			}},
			"input_schema": {"properties": {"query": {}, "authority_results": {}}},
		}},
	)
	mcp_context=SimpleNamespace(
		request=SimpleNamespace(user_id="user-123", idempotency_key=None, filters={}),
		context_strategy=ContextStrategyTrace(),
		session_id="sess-123",
		conversation_id="conv-123",
		langchain_config=None,
	)

	results, _, warnings=await client.execution._execute_selected_tools(
		tool_calls=[
			{"name": "legal_authority_search", "args": {"legal_research_query": {"primary_query": "lease"}}, "id": "call-search"},
			{"name": "precedent_research", "args": {"query": "analyze authorities"}, "id": "call-precedent"},
		],
		tools=[provider, consumer],
		mcp_context=mcp_context,
		business_id="biz-123",
		deadline=time.monotonic() + 10,
	)

	assert len(client.tool_executor.calls) == 1
	assert client.tool_executor.calls[0][0][0]["name"] == "legal_authority_search"
	assert warnings[-1]["code"] == "ARTIFACT_INSUFFICIENT"
	payload=json.loads(results[1].content)
	assert payload["error_code"] == "ARTIFACT_INSUFFICIENT"
	assert payload["missing_artifacts"] == ["authority_results"]


def test_optional_evidence_tool_materializes_with_trusted_scope():
	client=_client_for_preparation_tests()
	provider=SimpleNamespace(
		name="document_search",
		metadata={"mcp_tool": {
			"category": "search",
			"side_effect": "read",
			"provides": ["evidence_chunks"],
			"input_schema": {"properties": {"query": {}, "document_id": {}}},
		}},
	)
	consumer=SimpleNamespace(
		name="research_tool",
		metadata={"mcp_tool": {
			"category": "research",
			"side_effect": "read",
			"requires": [],
			"input_contract": {"accepted_context": {
				"evidence_chunks": {"mode": "optional_when_scoped", "target_arg": "evidence_chunks"}
			}},
			"input_schema": {"properties": {"query": {}}},
		}},
	)
	tool_calls=[{"name": "research_tool", "args": {"query": "research this matter"}, "id": "call-1"}]
	mcp_context=SimpleNamespace(
		request=SimpleNamespace(query="research this matter", filters={"document_id": "doc-123"}, metadata={}),
		policy=None,
		memory={},
	)

	updated, inserted, warnings=client.materialization._auto_materialize_missing_providers(
		tool_calls, [provider, consumer], {"document_search": provider, "research_tool": consumer}, mcp_context)

	assert inserted == ["document_search"]
	assert updated[0]["name"] == "document_search"
	assert updated[0]["args"]["document_id"] == "doc-123"
	assert updated[1]["_optional_materialized_artifacts"] == ["evidence_chunks"]
	assert warnings[-1]["code"] == "AUTO_MATERIALIZATION_APPLIED"


def test_optional_evidence_tool_does_not_auto_materialize_when_ce_plan_declines_evidence():
	client=_client_for_preparation_tests()
	provider=SimpleNamespace(
		name="document_search",
		metadata={"mcp_tool": {
			"category": "search",
			"side_effect": "read",
			"provides": ["evidence_chunks"],
			"input_schema": {"properties": {"query": {}, "document_id": {}}},
		}},
	)
	consumer=SimpleNamespace(
		name="risk_tool",
		metadata={"mcp_tool": {
			"category": "research",
			"side_effect": "read",
			"requires": [],
			"input_contract": {"accepted_context": {
				"evidence_chunks": {"mode": "optional_when_scoped", "target_arg": "evidence_chunks"}
			}},
			"input_schema": {"properties": {"query": {}}},
		}},
	)
	tool_calls=[{"name": "risk_tool", "args": {"query": "general risk framing"}, "id": "call-1"}]
	mcp_context=SimpleNamespace(
		request=SimpleNamespace(query="general risk framing", filters={"document_id": "doc-123"}, metadata={}),
		policy=None,
		memory={},
		evidence_plan=EvidencePlan(status="no_evidence_needed", planning_mode="hybrid_llm_validated"),
	)

	updated, inserted, warnings=client.materialization._auto_materialize_missing_providers(
		tool_calls, [provider, consumer], {"document_search": provider, "risk_tool": consumer}, mcp_context)

	assert updated == tool_calls
	assert inserted == []
	assert warnings == []


def test_apply_evidence_plan_inserts_provider_and_marks_optional_consumer():
	client=_client_for_preparation_tests()
	provider=SimpleNamespace(
		name="document_search",
		metadata={"mcp_tool": {
			"category": "retrieval",
			"side_effect": "read",
			"provides": ["evidence_chunks"],
			"input_schema": {"properties": {"query": {}, "document_id": {}, "limit": {}}},
		}},
	)
	consumer=SimpleNamespace(
		name="risk_tool",
		metadata={"mcp_tool": {
			"requires": [],
			"input_contract": {"accepted_context": {
				"evidence_chunks": {"mode": "optional_when_scoped", "target_arg": "evidence_chunks"}
			}},
		}},
	)
	strategy=ContextStrategyTrace()
	mcp_context=SimpleNamespace(
		context_strategy=strategy,
		evidence_plan=EvidencePlan(
			status="planned",
			planning_mode="hybrid_llm_validated",
			nodes=[EvidencePlanNode(
				node_id="ev_123",
				artifact_type="evidence_chunks",
				provider_tool="document_search",
				required=False,
				target_tools=["risk_tool"],
				query="risks from selected order",
				scope=EvidenceScope(document_id="doc-123", scope_source="selected_document"),
				budget=EvidenceBudget(max_items=4, max_tokens=2000, timeout_ms=5000),
			)],
		),
	)

	updated, inserted, warnings=client.materialization._apply_evidence_plan(
		tool_calls=[{"name": "risk_tool", "args": {"query": "risk"}, "id": "call-risk"}],
		tools=[provider, consumer],
		tool_by_name={"document_search": provider, "risk_tool": consumer},
		mcp_context=mcp_context,
	)

	assert inserted == ["document_search"]
	assert [call["name"] for call in updated] == ["document_search", "risk_tool"]
	assert updated[0]["args"] == {"query": "risks from selected order", "document_id": "doc-123", "limit": 4}
	assert updated[0]["_evidence_plan_node_id"] == "ev_123"
	assert updated[1]["_optional_materialized_artifacts"] == ["evidence_chunks"]
	assert updated[1]["_evidence_plan_requirements"]["evidence_chunks"] == [{
		"node_id": "ev_123",
		"artifact_type": "evidence_chunks",
		"required": False,
		"min_items": 1,
		"requires_citations": False,
		"on_insufficient": "degrade",
	}]
	assert [warning["code"] for warning in warnings] == ["EVIDENCE_PLAN_APPLIED"]
	assert strategy.actual.auto_inserted_tools == ["document_search"]


@pytest.mark.asyncio
async def test_evidence_plan_provider_artifact_feeds_required_consumer():
	client=_client_for_preparation_tests()
	client.tool_execution_timeout_seconds=5.0
	client.tool_executor=_EvidenceGraphToolExecutor()
	provider=SimpleNamespace(
		name="document_search",
		metadata={"mcp_tool": {
			"category": "retrieval",
			"side_effect": "read",
			"provides": ["evidence_chunks"],
			"output_artifacts": {
				"evidence_chunks": {"source_path": "data", "schema_version": "evidence_chunks.v1", "rank_by": "score"}
			},
			"input_schema": {"properties": {"query": {}, "document_id": {}, "limit": {}}},
		}},
	)
	consumer=SimpleNamespace(
		name="document_analyzer",
		metadata={"mcp_tool": {
			"requires": ["evidence_chunks"],
			"input_contract": {"accepted_context": {
				"evidence_chunks": {
					"mode": "required",
					"target_arg": "evidence_chunks",
					"max_items": 3,
					"max_tokens": 1000,
					"prefer": "top_ranked",
				}
			}},
			"input_schema": {"properties": {"query": {}}},
		}},
	)
	mcp_context=SimpleNamespace(
		request=SimpleNamespace(user_id="user-123", idempotency_key=None, filters={"document_id": "doc-123"}),
		context_strategy=ContextStrategyTrace(),
		session_id="sess-123",
		conversation_id="conv-123",
		langchain_config=None,
		evidence_plan=EvidencePlan(
			status="planned",
			planning_mode="deterministic_contract",
			nodes=[EvidencePlanNode(
				node_id="ev_required",
				artifact_type="evidence_chunks",
				provider_tool="document_search",
				required=True,
				target_tools=["document_analyzer"],
				query="compliance affidavit before next date",
				scope=EvidenceScope(document_id="doc-123", scope_source="selected_document"),
				budget=EvidenceBudget(max_items=3, max_tokens=1000, timeout_ms=5000),
			)],
		),
	)
	planned_calls, _, _=client.materialization._apply_evidence_plan(
		tool_calls=[{"name": "document_analyzer", "args": {"query": "summarize obligation"}, "id": "call-analysis"}],
		tools=[provider, consumer],
		tool_by_name={"document_search": provider, "document_analyzer": consumer},
		mcp_context=mcp_context,
	)

	results, executed, warnings=await client.execution._execute_selected_tools(
		tool_calls=planned_calls,
		tools=[provider, consumer],
		mcp_context=mcp_context,
		business_id="biz-123",
		deadline=time.monotonic() + 10,
	)

	assert [warning["code"] for warning in warnings] == []
	assert [call["name"] for call in executed] == ["document_search", "document_analyzer"]
	assert len(client.tool_executor.calls) == 2
	consumer_call = client.tool_executor.calls[1][0][0]
	assert consumer_call["name"] == "document_analyzer"
	assert consumer_call["args"]["evidence_chunks"][0]["excerpt"].startswith("The order requires")
	assert json.loads(results[1].content)["data"]["received_evidence"] is True
	assert mcp_context.context_strategy.actual.artifact_count == 1
	assert mcp_context.context_strategy.actual.artifact_admission_count == 1


@pytest.mark.asyncio
async def test_required_evidence_blocks_when_provider_returns_too_few_items():
	client=_client_for_preparation_tests()
	client.tool_execution_timeout_seconds=5.0
	client.tool_executor=_EvidenceGraphToolExecutor()
	provider=SimpleNamespace(
		name="document_search",
		metadata={"mcp_tool": {
			"category": "retrieval",
			"side_effect": "read",
			"provides": ["evidence_chunks"],
			"output_artifacts": {
				"evidence_chunks": {"source_path": "data", "schema_version": "evidence_chunks.v1", "rank_by": "score"}
			},
			"input_schema": {"properties": {"query": {}, "document_id": {}, "limit": {}}},
		}},
	)
	consumer=SimpleNamespace(
		name="document_analyzer",
		metadata={"mcp_tool": {
			"requires": ["evidence_chunks"],
			"input_contract": {"accepted_context": {
				"evidence_chunks": {
					"mode": "required",
					"target_arg": "evidence_chunks",
					"max_items": 3,
					"max_tokens": 1000,
				}
			}},
			"input_schema": {"properties": {"query": {}}},
		}},
	)
	mcp_context=SimpleNamespace(
		request=SimpleNamespace(user_id="user-123", idempotency_key=None, filters={"document_id": "doc-123"}),
		context_strategy=ContextStrategyTrace(),
		session_id="sess-123",
		conversation_id="conv-123",
		langchain_config=None,
		evidence_plan=EvidencePlan(
			status="planned",
			planning_mode="deterministic_contract",
			nodes=[EvidencePlanNode(
				node_id="ev_required",
				artifact_type="evidence_chunks",
				provider_tool="document_search",
				required=True,
				target_tools=["document_analyzer"],
				query="compliance affidavit before next date",
				scope=EvidenceScope(document_id="doc-123", scope_source="selected_document"),
				budget=EvidenceBudget(max_items=3, max_tokens=1000, timeout_ms=5000),
				min_items=2,
				on_insufficient="block",
			)],
		),
	)
	planned_calls, _, _=client.materialization._apply_evidence_plan(
		tool_calls=[{"name": "document_analyzer", "args": {"query": "summarize obligation"}, "id": "call-analysis"}],
		tools=[provider, consumer],
		tool_by_name={"document_search": provider, "document_analyzer": consumer},
		mcp_context=mcp_context,
	)

	results, executed, warnings=await client.execution._execute_selected_tools(
		tool_calls=planned_calls,
		tools=[provider, consumer],
		mcp_context=mcp_context,
		business_id="biz-123",
		deadline=time.monotonic() + 10,
	)

	assert [call["name"] for call in executed] == ["document_search", "document_analyzer"]
	assert len(client.tool_executor.calls) == 1
	assert client.tool_executor.calls[0][0][0]["name"] == "document_search"
	assert warnings[-1]["code"] == "EVIDENCE_INSUFFICIENT"
	payload=json.loads(results[1].content)
	assert payload["error_code"] == "EVIDENCE_INSUFFICIENT"
	assert payload["missing_artifacts"] == ["evidence_chunks"]


def test_optional_evidence_tool_materializes_with_active_focus_scope():
	client=_client_for_preparation_tests()
	provider=SimpleNamespace(
		name="document_search",
		metadata={"mcp_tool": {
			"category": "search",
			"side_effect": "read",
			"provides": ["evidence_chunks"],
			"input_schema": {"properties": {"query": {}, "document_ids": {}}},
		}},
	)
	consumer=SimpleNamespace(
		name="research_tool",
		metadata={"mcp_tool": {
			"category": "research",
			"side_effect": "read",
			"requires": [],
			"input_contract": {"accepted_context": {
				"evidence_chunks": {"mode": "optional_when_scoped", "target_arg": "evidence_chunks"}
			}},
			"input_schema": {"properties": {"query": {}}},
		}},
	)
	tool_calls=[{"name": "research_tool", "args": {"query": "tell me more"}, "id": "call-1"}]
	mcp_context=SimpleNamespace(
		request=SimpleNamespace(query="tell me more", filters={}, metadata={}),
		policy=None,
		memory={"active_focus": {"focus_type": "document", "document_id": "doc-prior"}},
	)

	updated, inserted, warnings=client.materialization._auto_materialize_missing_providers(
		tool_calls, [provider, consumer], {"document_search": provider, "research_tool": consumer}, mcp_context)

	assert inserted == ["document_search"]
	assert updated[0]["name"] == "document_search"
	assert updated[0]["args"]["document_ids"] == ["doc-prior"]
	assert updated[1]["_optional_materialized_artifacts"] == ["evidence_chunks"]
	assert warnings[-1]["code"] == "AUTO_MATERIALIZATION_APPLIED"


def test_optional_evidence_tool_materializes_with_active_project_scope():
	client=_client_for_preparation_tests()
	provider=SimpleNamespace(
		name="document_search",
		metadata={"mcp_tool": {
			"category": "search",
			"side_effect": "read",
			"provides": ["evidence_chunks"],
			"input_schema": {"properties": {"query": {}, "project_id": {}, "limit": {}}},
		}},
	)
	consumer=SimpleNamespace(
		name="research_tool",
		metadata={"mcp_tool": {
			"category": "research",
			"side_effect": "read",
			"requires": [],
			"input_contract": {"accepted_context": {
				"evidence_chunks": {"mode": "optional_when_scoped", "target_arg": "evidence_chunks"}
			}},
			"input_schema": {"properties": {"query": {}}},
		}},
	)
	tool_calls=[{"name": "research_tool", "args": {"query": "tell me more"}, "id": "call-1"}]
	mcp_context=SimpleNamespace(
		request=SimpleNamespace(query="tell me more", filters={}, metadata={}),
		policy=None,
		memory={"active_focus": {"focus_type": "project", "project_id": "proj-prior"}},
	)

	updated, inserted, warnings=client.materialization._auto_materialize_missing_providers(
		tool_calls, [provider, consumer], {"document_search": provider, "research_tool": consumer}, mcp_context)

	assert inserted == ["document_search"]
	assert updated[0]["name"] == "document_search"
	assert updated[0]["args"]["project_id"] == "proj-prior"
	assert updated[1]["_optional_materialized_artifacts"] == ["evidence_chunks"]
	assert warnings[-1]["code"] == "AUTO_MATERIALIZATION_APPLIED"


def test_apply_evidence_plan_uses_document_list_scope_for_provider():
	client=_client_for_preparation_tests()
	provider=SimpleNamespace(
		name="document_search",
		metadata={"mcp_tool": {
			"category": "search",
			"side_effect": "read",
			"provides": ["evidence_chunks"],
			"input_schema": {"properties": {"query": {}, "document_ids": {}, "limit": {}}},
		}},
	)
	consumer=SimpleNamespace(
		name="risk_tool",
		metadata={"mcp_tool": {
			"category": "analysis",
			"side_effect": "read",
			"requires": [],
			"input_contract": {"accepted_context": {
				"evidence_chunks": {"mode": "optional_when_scoped", "target_arg": "evidence_chunks"}
			}},
			"input_schema": {"properties": {"query": {}}},
		}},
	)
	plan=EvidencePlan(status="planned", planning_mode="test", nodes=[
		EvidencePlanNode(
			node_id="ev-1",
			artifact_type="evidence_chunks",
			provider_tool="document_search",
			target_tools=["risk_tool"],
			query="matter risks",
			scope=EvidenceScope(document_ids=["doc-1"], scope_source="test"),
			budget=EvidenceBudget(max_items=7, max_tokens=3000),
		)
	])
	tool_calls=[{"name": "risk_tool", "args": {"query": "risks"}, "id": "call-1"}]
	mcp_context=SimpleNamespace(evidence_plan=plan)

	updated, inserted, warnings=client.materialization._apply_evidence_plan(
		tool_calls=tool_calls,
		tools=[provider, consumer],
		tool_by_name={"document_search": provider, "risk_tool": consumer},
		mcp_context=mcp_context)

	assert inserted == ["document_search"]
	assert [call["name"] for call in updated] == ["document_search", "risk_tool"]
	assert updated[0]["args"] == {"query": "matter risks", "document_ids": ["doc-1"], "limit": 7}
	assert updated[1]["_optional_materialized_artifacts"] == ["evidence_chunks"]
	assert warnings[0]["code"] == "EVIDENCE_PLAN_APPLIED"


def test_auto_materialization_does_not_override_evidence_plan_no_evidence_decision():
	client=_client_for_preparation_tests()
	provider=SimpleNamespace(
		name="document_search",
		metadata={"mcp_tool": {
			"category": "search",
			"side_effect": "read",
			"provides": ["evidence_chunks"],
			"input_schema": {"properties": {"query": {}, "document_id": {}}},
		}},
	)
	consumer=SimpleNamespace(
		name="risk_tool",
		metadata={"mcp_tool": {
			"category": "analysis",
			"side_effect": "read",
			"requires": [],
			"input_contract": {"accepted_context": {
				"evidence_chunks": {"mode": "optional_when_scoped", "target_arg": "evidence_chunks"}
			}},
			"input_schema": {"properties": {"query": {}}},
		}},
	)
	tool_calls=[{"name": "risk_tool", "args": {"query": "general risks"}, "id": "call-1"}]
	mcp_context=SimpleNamespace(
		request=SimpleNamespace(query="general risks", filters={"document_id": "doc-1"}, metadata={}),
		evidence_plan=EvidencePlan(status="no_evidence_needed", planning_mode="hybrid_llm_validated"),
		policy=None,
		memory={},
	)

	updated, inserted, warnings=client.materialization._auto_materialize_missing_providers(
		tool_calls, [provider, consumer], {"document_search": provider, "risk_tool": consumer}, mcp_context)

	assert updated == tool_calls
	assert inserted == []
	assert warnings == []


def test_required_evidence_tool_does_not_search_documents_for_unscoped_general_query():
	client=_client_for_preparation_tests()
	provider=SimpleNamespace(
		name="document_search",
		metadata={"mcp_tool": {
			"category": "search",
			"side_effect": "read",
			"provides": ["evidence_chunks"],
			"input_schema": {"properties": {"query": {}, "document_ids": {}}},
		}},
	)
	consumer=SimpleNamespace(
		name="document_dependent_tool",
		metadata={"mcp_tool": {
			"category": "analysis",
			"side_effect": "read",
			"requires": ["evidence_chunks"],
			"input_schema": {"properties": {"query": {}}},
		}},
	)
	tool_calls=[{"name": "document_dependent_tool", "args": {"query": "what is the general rule?"}, "id": "call-1"}]
	mcp_context=SimpleNamespace(
		request=SimpleNamespace(query="what is the general rule?", filters={}, metadata={}),
		policy=None,
		memory={},
	)

	updated, inserted, warnings=client.materialization._auto_materialize_missing_providers(
		tool_calls, [provider, consumer], {"document_search": provider, "document_dependent_tool": consumer}, mcp_context)

	assert updated == tool_calls
	assert inserted == []
	assert [warning["code"] for warning in warnings] == [
		"EVIDENCE_SCOPE_REQUIRED",
		"UNSCOPED_EVIDENCE_CONSUMER_SKIPPED",
	]


@pytest.mark.asyncio
async def test_selected_evidence_provider_is_blocked_without_concrete_scope():
	client=_client_for_preparation_tests()
	client.tool_execution_timeout_seconds=5.0
	client.tool_executor=_RecordingToolExecutor()
	tool=SimpleNamespace(
		name="document_search",
		metadata={"mcp_tool": {
			"category": "search",
			"side_effect": "read",
			"provides": ["evidence_chunks"],
			"input_schema": {"properties": {"query": {}, "document_ids": {}}},
		}},
	)
	strategy=ContextStrategyTrace()
	mcp_context=SimpleNamespace(
		request=SimpleNamespace(
			query="written statement not filed and ex parte evidence marked before judgment",
			filters={},
			metadata={},
			user_id="user-123",
			idempotency_key=None,
		),
		context_strategy=strategy,
		memory={"active_focus": {"focus_type": "document", "document_filename": "Label Only.pdf"}},
		session_id="sess-123",
		conversation_id="conv-123",
		langchain_config=None,
	)

	results, executed, warnings=await client.execution._execute_selected_tools(
		tool_calls=[{"name": "document_search", "args": {"query": "general legal procedure"}, "id": "call-1"}],
		tools=[tool],
		mcp_context=mcp_context,
		business_id="biz-123",
		deadline=time.monotonic() + 10,
	)

	assert client.tool_executor.calls == []
	assert executed[0]["name"] == "document_search"
	assert [warning["code"] for warning in warnings] == ["EVIDENCE_SCOPE_REQUIRED"]
	assert strategy.actual.blocked_tools == ["document_search"]
	assert strategy.actual.blocked_tool_reasons == [{"tool": "document_search", "reason": "missing_evidence_scope"}]
	payload=json.loads(results[0].content)
	assert payload["error_code"] == "EVIDENCE_SCOPE_REQUIRED"
	assert payload["missing_artifacts"] == ["missing_evidence_scope"]


@pytest.mark.asyncio
async def test_execute_selected_tools_skips_when_deadline_is_exhausted():
	client=_client_for_preparation_tests()
	client.tool_execution_timeout_seconds=5.0
	client.tool_executor=_RecordingToolExecutor()

	results, executed, warnings=await client.execution._execute_selected_tools(
		tool_calls=[{"name": "search_tool", "args": {"query": "lease"}, "id": "call-1"}],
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
	assert executed == [{"name": "search_tool", "args": {"query": "lease"}, "id": "call-1"}]
	assert [warning["code"] for warning in warnings] == ["TOOL_EXECUTION_SKIPPED"]
	assert client.tool_executor.calls == []


@pytest.mark.asyncio
async def test_execute_selected_tools_blocks_missing_required_artifact():
	client=_client_for_preparation_tests()
	client.tool_execution_timeout_seconds=5.0
	client.tool_executor=_RecordingToolExecutor()
	tool=SimpleNamespace(
		name="consumer_tool",
		metadata={"mcp_tool": {
			"requires": ["evidence_chunks"],
			"input_schema": {"properties": {"query": {}}},
		}},
	)

	results, executed, warnings=await client.execution._execute_selected_tools(
		tool_calls=[{"name": "consumer_tool", "args": {"query": "summarize"}, "id": "call-1"}],
		tools=[tool],
		mcp_context=SimpleNamespace(
			request=SimpleNamespace(user_id="user-123", idempotency_key=None, filters={"document_id": "doc-123"}),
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
	payload=json.loads(results[0].content)
	assert payload["error_code"] == "TOOL_REQUIRED_ARTIFACT_MISSING"
	assert payload["missing_artifacts"] == ["evidence_chunks"]


@pytest.mark.asyncio
async def test_execute_selected_tools_uses_evidence_plan_block_reason_for_required_evidence():
	client=_client_for_preparation_tests()
	client.tool_execution_timeout_seconds=5.0
	client.tool_executor=_RecordingToolExecutor()
	tool=SimpleNamespace(
		name="consumer_tool",
		metadata={"mcp_tool": {
			"requires": ["evidence_chunks"],
			"input_schema": {"properties": {"query": {}}},
		}},
	)

	results, executed, warnings=await client.execution._execute_selected_tools(
		tool_calls=[{"name": "consumer_tool", "args": {"query": "summarize"}, "id": "call-1"}],
		tools=[tool],
		mcp_context=SimpleNamespace(
			request=SimpleNamespace(user_id="user-123", idempotency_key=None, filters={}),
			context_strategy=ContextStrategyTrace(),
			evidence_plan=EvidencePlan(status="scope_required", planning_mode="deterministic_contract"),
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
	payload=json.loads(results[0].content)
	assert payload["error_code"] == "SCOPE_REQUIRED"
	assert payload["missing_artifacts"] == ["evidence_chunks"]


@pytest.mark.asyncio
async def test_execute_selected_tools_falls_back_when_optional_artifact_graph_cycles():
	client=_client_for_preparation_tests()
	client.tool_execution_timeout_seconds=5.0
	client.tool_executor=_EchoToolExecutor()
	tools=[
		SimpleNamespace(name="tool_a", metadata={"mcp_tool": {"provides": ["artifact_a"]}}),
		SimpleNamespace(name="tool_b", metadata={"mcp_tool": {"provides": ["artifact_b"]}}),
	]
	tool_calls=[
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

	results, executed, warnings=await client.execution._execute_selected_tools(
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


@pytest.mark.asyncio
async def test_retrieval_recovery_executes_alternative_queries_after_empty_original_fallback():
	client=_client_for_preparation_tests()
	client.tool_execution_timeout_seconds=5.0
	client.recovery_generation_timeout_seconds=5.0
	client.language_model_client=_AlternativeQueryLLM()
	client.tool_executor=_RecoveryToolExecutor()
	tool=SimpleNamespace(
		name="document_search",
		metadata={"mcp_tool": {
			"category": "search",
			"side_effect": "read",
			"input_schema": {"properties": {"query": {}}},
		}},
	)
	mcp_context=SimpleNamespace(
		request=SimpleNamespace(user_id="user-123", idempotency_key=None, domain="all"),
		session_id="sess-123",
		conversation_id="conv-123",
		langchain_config=None,
	)

	results, calls, warnings=await client.recovery._attempt_retrieval_recovery(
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
	assert json.loads(results[0].content)["data"]["answer"] == "Alternative evidence found"
	assert calls[0]["args"]["query"] == "alternative payment terms"
	assert len(client.tool_executor.calls) == 2


@pytest.mark.asyncio
async def test_retrieval_recovery_skips_when_remaining_budget_is_too_small():
	client=_client_for_preparation_tests()
	client.retrieval_tool_categories={"search"}
	client.min_recovery_budget_seconds=5.0
	client.tool_executor=_RecordingToolExecutor()
	tool=SimpleNamespace(
		name="document_search",
		metadata={"mcp_tool": {
			"category": "search",
			"side_effect": "read",
			"input_schema": {"properties": {"query": {}}},
		}},
	)
	mcp_context=SimpleNamespace(
		request=SimpleNamespace(user_id="user-123", idempotency_key=None, domain="all"),
		context_strategy=SimpleNamespace(query_type="retrieval"),
		session_id="sess-123",
		conversation_id="conv-123",
		langchain_config=None,
	)

	results, calls, warnings=await client.recovery.maybe_recover_retrieval(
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
	client=_client_for_preparation_tests()
	client.recovery_generation_timeout_seconds=5.0
	client.language_model_client=_FailingAlternativeQueryLLM()
	client.tool_executor=_RecordingToolExecutor()
	tool=SimpleNamespace(
		name="document_search",
		metadata={"mcp_tool": {
			"category": "search",
			"side_effect": "read",
			"input_schema": {"properties": {"query": {}}},
		}},
	)
	mcp_context=SimpleNamespace(
		request=SimpleNamespace(user_id="user-123", idempotency_key=None, domain="all"),
		session_id="sess-123",
		conversation_id="conv-123",
		langchain_config=None,
	)

	results, calls, warnings=await client.recovery._attempt_retrieval_recovery(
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
	client=_client_for_preparation_tests()
	client.recovery_generation_timeout_seconds=5.0
	client.tool_executor=_RecordingToolExecutor()
	tool=SimpleNamespace(
		name="document_search",
		metadata={"mcp_tool": {
			"category": "search",
			"side_effect": "read",
			"input_schema": {"properties": {"query": {}}},
		}},
	)
	mcp_context=SimpleNamespace(
		request=SimpleNamespace(user_id="user-123", idempotency_key=None, domain="all"),
		session_id="sess-123",
		conversation_id="conv-123",
		langchain_config=None,
	)

	results, calls, warnings=await client.recovery._attempt_retrieval_recovery(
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


def test_retrieval_fallback_does_not_treat_generic_help_as_document_grounded():
	assert ToolSelection._is_capability_help_query("hello, what can you do?")
	assert not ToolSelection._looks_document_grounded_query("hello, what can you do?", "comparative")


def test_retrieval_fallback_does_not_treat_general_comparison_as_document_grounded():
	query="what is the difference between an llc and a partnership?"

	assert not ToolSelection._looks_document_grounded_query(query, "comparative")


def test_retrieval_fallback_keeps_document_comparison_coverage():
	query="compare the payment terms across my uploaded contracts"

	assert ToolSelection._looks_document_grounded_query(query, "comparative")


def test_retrieval_fallback_does_not_treat_legal_procedure_words_as_document_scope():
	query="written statement not filed and ex parte evidence marked before judgment"

	assert not ToolSelection._looks_document_grounded_query(query, "analytical")
