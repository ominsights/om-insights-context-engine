import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from context_engine.evidence.models import EvidenceBudget, EvidencePlan, EvidencePlanNode, EvidenceScope
from context_engine.evidence.planner import ContractBoundEvidencePlanner
from context_engine.scope.evidence_scope import has_concrete_evidence_scope


class _LLM:
	def __init__(self, payload):
		self.payload = payload
		self.calls = []

	async def ainvoke(self, messages):
		self.calls.append(messages)
		if isinstance(self.payload, Exception):
			raise self.payload
		return AIMessage(content=self.payload)


def _tool(name, metadata):
	return SimpleNamespace(name=name, metadata={"mcp_tool": metadata})


def _provider():
	return _tool("document_search", {
		"side_effect": "read",
		"provides": ["evidence_chunks"],
		"input_schema": {"properties": {"query": {}, "document_ids": {}, "project_id": {}, "limit": {}}},
		"output_artifacts": {
			"evidence_chunks": {
				"source_path": "data",
				"schema_version": "evidence_chunks.v1",
				"source_id": "uploaded_documents",
			}
		},
	})


def _document_id_only_provider():
	return _tool("document_search", {
		"side_effect": "read",
		"provides": ["evidence_chunks"],
		"input_schema": {"properties": {"query": {}, "document_id": {}, "limit": {}}},
		"output_artifacts": {
			"evidence_chunks": {
				"source_path": "data",
				"schema_version": "evidence_chunks.v1",
				"source_id": "uploaded_documents",
			}
		},
	})


def _provider_without_input_schema():
	return _tool("document_search", {
		"side_effect": "read",
		"provides": ["evidence_chunks"],
		"output_artifacts": {
			"evidence_chunks": {
				"source_path": "data",
				"schema_version": "evidence_chunks.v1",
				"source_id": "uploaded_documents",
			}
		},
	})


def _required_consumer(name="document_analyzer"):
	return _tool(name, {
		"requires": ["evidence_chunks"],
		"input_contract": {"accepted_context": {
			"evidence_chunks": {"mode": "required", "max_items": 12, "max_tokens": 6000}
		}},
		"input_schema": {"properties": {"query": {}}},
	})


def _optional_consumer(name="risk_tool"):
	return _tool(name, {
		"requires": [],
		"input_contract": {"accepted_context": {
			"evidence_chunks": {
				"mode": "optional_when_scoped",
				"target_arg": "evidence_chunks",
				"max_items": 12,
				"max_tokens": 6000,
				"use_when": ["specific scoped matter analysis"],
				"avoid_when": ["general research"],
			}
		}},
		"input_schema": {"properties": {"query": {}}},
	})


def _intrinsic_context_consumer(name="risk_tool"):
	return _tool(name, {
		"requires": ["request_context"],
		"input_contract": {"accepted_context": {
			"request_context": {"mode": "required"},
			"evidence_chunks": {
				"mode": "optional_when_scoped",
				"target_arg": "evidence_chunks",
				"max_items": 12,
				"max_tokens": 6000,
			},
		}},
		"input_schema": {"properties": {"query": {}}},
	})


def _context(filters=None, metadata=None, memory=None, policy=None, document_filenames=None):
	return SimpleNamespace(
		request=SimpleNamespace(
			query="analyze this",
			filters=filters or {},
			metadata=metadata or {},
			domain="all",
			document_filenames=document_filenames or [],
		),
		memory=memory or {},
		policy=policy,
	)


def _policy(**kwargs):
	return SimpleNamespace(**kwargs)


@pytest.mark.asyncio
async def test_required_evidence_with_scope_is_planned_without_llm():
	llm = _LLM(json.dumps({"decision": "no_evidence_needed"}))
	planner = ContractBoundEvidencePlanner(language_model_client=llm)

	plan = await planner.plan(
		query="summarize selected documents",
		tool_calls=[{"name": "document_analyzer", "args": {"query": "summarize"}, "id": "call-1"}],
		tools=[_provider(), _required_consumer()],
		mcp_context=_context(filters={"document_ids": ["doc-1", "doc-2"]}),
	)

	assert plan.status == "planned"
	assert plan.planning_mode == "deterministic_contract"
	assert llm.calls == []
	assert plan.nodes[0].provider_tool == "document_search"
	assert plan.nodes[0].target_tools == ["document_analyzer"]
	assert plan.nodes[0].scope.document_ids == ["doc-1", "doc-2"]


@pytest.mark.asyncio
async def test_required_evidence_without_scope_is_explicit_scope_required():
	planner = ContractBoundEvidencePlanner(language_model_client=_LLM("{}"))

	plan = await planner.plan(
		query="summarize selected documents",
		tool_calls=[{"name": "document_analyzer", "args": {}, "id": "call-1"}],
		tools=[_provider(), _required_consumer()],
		mcp_context=_context(),
	)

	assert plan.status == "scope_required"
	assert plan.nodes == []
	assert plan.blocked[0]["reason"] == "scope_required"


@pytest.mark.asyncio
async def test_required_evidence_does_not_treat_focus_filename_as_scope():
	planner = ContractBoundEvidencePlanner(language_model_client=_LLM("{}"))

	plan = await planner.plan(
		query="summarize the active document",
		tool_calls=[{"name": "document_analyzer", "args": {}, "id": "call-1"}],
		tools=[_provider(), _required_consumer()],
		mcp_context=_context(memory={
			"active_focus": {
				"focus_type": "document",
				"document_filename": "Label Only.pdf",
			}
		}),
	)

	assert plan.status == "scope_required"
	assert plan.nodes == []
	assert plan.blocked[0]["reason"] == "scope_required"


@pytest.mark.asyncio
async def test_required_evidence_does_not_treat_request_filenames_as_scope():
	planner = ContractBoundEvidencePlanner(language_model_client=_LLM("{}"))

	plan = await planner.plan(
		query="analyze my contract",
		tool_calls=[{"name": "document_analyzer", "args": {}, "id": "call-1"}],
		tools=[_provider(), _required_consumer()],
		mcp_context=_context(document_filenames=["Single Contract.pdf"]),
	)

	assert plan.status == "scope_required"
	assert plan.nodes == []
	assert plan.blocked[0]["reason"] == "scope_required"


@pytest.mark.asyncio
async def test_required_evidence_can_use_active_project_scope():
	planner = ContractBoundEvidencePlanner(language_model_client=_LLM("{}"))

	plan = await planner.plan(
		query="summarize the active matter",
		tool_calls=[{"name": "document_analyzer", "args": {}, "id": "call-1"}],
		tools=[_provider(), _required_consumer()],
		mcp_context=_context(memory={
			"active_focus": {
				"focus_type": "project",
				"project_id": "proj-123",
				"source": "scope_ledger",
			}
		}),
	)

	assert plan.status == "planned"
	assert plan.nodes[0].scope.project_id == "proj-123"
	assert plan.nodes[0].scope.scope_source == "scope_ledger"


@pytest.mark.asyncio
async def test_required_evidence_without_provider_is_explicit_provider_unavailable():
	planner = ContractBoundEvidencePlanner(language_model_client=_LLM("{}"))

	plan = await planner.plan(
		query="summarize selected documents",
		tool_calls=[{"name": "document_analyzer", "args": {}, "id": "call-1"}],
		tools=[_required_consumer()],
		mcp_context=_context(filters={"document_id": "doc-1"}),
	)

	assert plan.status == "provider_unavailable"
	assert plan.nodes == []
	assert plan.blocked[0]["reason"] == "provider_unavailable"


@pytest.mark.asyncio
async def test_required_evidence_provider_available_when_policy_allows_consumer_only():
	planner = ContractBoundEvidencePlanner(language_model_client=_LLM("{}"))

	plan = await planner.plan(
		query="summarize selected documents",
		tool_calls=[{"name": "document_analyzer", "args": {}, "id": "call-1"}],
		tools=[_provider(), _required_consumer()],
		mcp_context=_context(
			filters={"document_id": "doc-1"},
			policy=_policy(allowed_tools=["document_analyzer"], blocked_tools=[], max_tool_calls=2),
		),
	)

	assert plan.status == "planned"
	assert plan.nodes[0].provider_tool == "document_search"


@pytest.mark.asyncio
async def test_required_evidence_respects_max_tool_calls_policy():
	planner = ContractBoundEvidencePlanner(language_model_client=_LLM("{}"))

	plan = await planner.plan(
		query="summarize selected documents",
		tool_calls=[{"name": "document_analyzer", "args": {}, "id": "call-1"}],
		tools=[_provider(), _required_consumer()],
		mcp_context=_context(filters={"document_id": "doc-1"}, policy=_policy(max_tool_calls=1)),
	)

	assert plan.status == "policy_blocked"
	assert plan.nodes == []
	assert plan.warnings[0]["code"] == "EVIDENCE_POLICY_BLOCKED"


@pytest.mark.asyncio
async def test_required_evidence_policy_does_not_double_count_selected_provider():
	planner = ContractBoundEvidencePlanner(language_model_client=_LLM("{}"))

	plan = await planner.plan(
		query="summarize selected documents",
		tool_calls=[
			{"name": "document_search", "args": {"query": "summarize"}, "id": "call-provider"},
			{"name": "document_analyzer", "args": {}, "id": "call-consumer"},
		],
		tools=[_provider(), _required_consumer()],
		mcp_context=_context(filters={"document_id": "doc-1"}, policy=_policy(max_tool_calls=2)),
	)

	assert plan.status == "planned"
	assert len(plan.nodes) == 1
	assert plan.nodes[0].provider_tool == "document_search"


@pytest.mark.asyncio
async def test_optional_evidence_without_scope_for_general_query_does_not_guess():
	planner = ContractBoundEvidencePlanner(language_model_client=_LLM("{}"))

	plan = await planner.plan(
		query="what are common risks in this kind of work?",
		tool_calls=[{"name": "risk_tool", "args": {}, "id": "call-1"}],
		tools=[_provider(), _optional_consumer()],
		mcp_context=_context(),
	)

	assert plan.status == "no_evidence_needed"
	assert plan.nodes == []
	assert plan.warnings[0]["code"] == "OPTIONAL_EVIDENCE_SCOPE_ABSENT"


@pytest.mark.asyncio
async def test_optional_evidence_without_scope_for_document_intent_requests_clarification():
	planner = ContractBoundEvidencePlanner(language_model_client=_LLM("{}"))

	plan = await planner.plan(
		query="analyze the uploaded document",
		tool_calls=[{"name": "risk_tool", "args": {}, "id": "call-1"}],
		tools=[_provider(), _optional_consumer()],
		mcp_context=_context(),
	)

	assert plan.status == "clarification_required"
	assert plan.nodes == []


@pytest.mark.asyncio
async def test_optional_evidence_with_scope_uses_validated_llm_plan():
	payload = json.dumps({
		"decision": "use_evidence",
		"reason": "Scoped matter evidence helps distinguish real risks",
		"nodes": [{
			"artifact_type": "evidence_chunks",
			"provider_tool": "document_search",
			"target_tools": ["risk_tool"],
			"query": "risk issues in selected documents",
			"budget": {"max_items": 10, "max_tokens": 5000, "timeout_ms": 6000},
			"sufficiency": {"min_items": 2, "requires_citations": True, "on_insufficient": "degrade"},
			"confidence": 0.82,
			"reason": "The user selected matter scope",
		}],
	})
	planner = ContractBoundEvidencePlanner(language_model_client=_LLM(payload))

	plan = await planner.plan(
		query="what are the risks in this matter?",
		tool_calls=[{"name": "risk_tool", "args": {}, "id": "call-1"}],
		tools=[_provider(), _optional_consumer()],
		mcp_context=_context(filters={"document_id": "doc-1"}),
	)

	assert plan.status == "planned"
	assert plan.planning_mode == "hybrid_llm_validated"
	assert plan.nodes[0].required is False
	assert plan.nodes[0].target_tools == ["risk_tool"]
	assert plan.nodes[0].scope.document_id == "doc-1"
	assert plan.nodes[0].budget.max_items == 10
	assert plan.nodes[0].min_items == 2
	assert plan.nodes[0].requires_citations is True
	assert plan.nodes[0].on_insufficient == "degrade"


@pytest.mark.asyncio
async def test_optional_evidence_llm_gate_uses_deterministic_scoped_contracts():
	payload = json.dumps({
		"decision": "use_evidence",
		"nodes": [{
			"artifact_type": "evidence_chunks",
			"provider_tool": "document_search",
			"target_tools": ["risk_tool"],
		}],
	})
	llm = _LLM(payload)
	planner = ContractBoundEvidencePlanner(
		language_model_client=llm,
		optional_llm_enabled=False,
	)

	plan = await planner.plan(
		query="analyze this scoped contract",
		tool_calls=[{"name": "risk_tool", "args": {}, "id": "call-1"}],
		tools=[_provider(), _optional_consumer()],
		mcp_context=_context(filters={"document_ids": ["doc-1"]}),
	)

	assert plan.status == "planned"
	assert len(plan.nodes) == 1
	assert plan.nodes[0].required is False
	assert plan.nodes[0].provider_tool == "document_search"
	assert plan.nodes[0].target_tools == ["risk_tool"]
	assert llm.calls == []
	assert "Scoped optional evidence contracts planned deterministically" in plan.reasons

	required_plan = await planner.plan(
		query="analyze this scoped contract",
		tool_calls=[{"name": "document_analyzer", "args": {}, "id": "call-required"}],
		tools=[_provider(), _required_consumer()],
		mcp_context=_context(filters={"document_ids": ["doc-1"]}),
	)

	assert required_plan.status == "planned"
	assert required_plan.nodes[0].required is True
	assert llm.calls == []


@pytest.mark.asyncio
async def test_intrinsic_request_context_does_not_trigger_provider_planning():
	planner = ContractBoundEvidencePlanner(language_model_client=_LLM("{}"), optional_llm_enabled=False)

	plan = await planner.plan(
		query="what are the risks in this matter?",
		tool_calls=[{"name": "risk_tool", "args": {}, "id": "call-1"}],
		tools=[_provider(), _intrinsic_context_consumer()],
		mcp_context=_context(filters={"document_ids": ["doc-1"]}),
	)

	assert plan.status == "planned"
	assert len(plan.nodes) == 1
	assert plan.nodes[0].artifact_type == "evidence_chunks"
	assert plan.nodes[0].target_tools == ["risk_tool"]
	assert plan.blocked == []
	assert plan.warnings == []


@pytest.mark.asyncio
async def test_optional_evidence_accepts_single_fenced_json_block():
	payload = """```json
{"decision":"use_evidence","nodes":[{"artifact_type":"evidence_chunks","provider_tool":"document_search","target_tools":["risk_tool"]}]}
```"""
	planner = ContractBoundEvidencePlanner(language_model_client=_LLM(payload))

	plan = await planner.plan(
		query="analyze this scoped contract",
		tool_calls=[{"name": "risk_tool", "args": {}, "id": "call-1"}],
		tools=[_provider(), _optional_consumer()],
		mcp_context=_context(filters={"document_ids": ["doc-1"]}),
	)

	assert plan.status == "planned"
	assert plan.nodes[0].provider_tool == "document_search"


@pytest.mark.asyncio
async def test_optional_evidence_planner_receives_document_filenames_as_labels_only():
	payload = json.dumps({"decision": "no_evidence_needed", "reason": "general"})
	llm = _LLM(payload)
	planner = ContractBoundEvidencePlanner(language_model_client=llm)
	filenames = [f"Doc {index}.pdf" for index in range(12)]

	plan = await planner.plan(
		query="what are the risks in this matter?",
		tool_calls=[{"name": "risk_tool", "args": {}, "id": "call-1"}],
		tools=[_provider(), _optional_consumer()],
		mcp_context=_context(filters={"document_id": "doc-1"}, document_filenames=filenames),
	)

	planner_payload = json.loads(llm.calls[0][1].content)
	assert plan.status == "no_evidence_needed"
	assert planner_payload["document_filenames"] == filenames[:10]
	assert planner_payload["trusted_scope"]["has_scope"] is True


@pytest.mark.asyncio
async def test_required_and_optional_nodes_share_same_provider_call():
	payload = json.dumps({
		"decision": "use_evidence",
		"nodes": [{
			"artifact_type": "evidence_chunks",
			"provider_tool": "document_search",
			"target_tools": ["risk_tool"],
			"query": "risk issues in selected documents",
		}],
	})
	planner = ContractBoundEvidencePlanner(language_model_client=_LLM(payload))

	plan = await planner.plan(
		query="analyze and risk review selected documents",
		tool_calls=[
			{"name": "document_analyzer", "args": {}, "id": "call-required"},
			{"name": "risk_tool", "args": {}, "id": "call-optional"},
		],
		tools=[_provider(), _required_consumer(), _optional_consumer()],
		mcp_context=_context(filters={"document_id": "doc-1"}),
	)

	assert plan.status == "planned"
	assert len(plan.nodes) == 1
	assert plan.nodes[0].required is True
	assert plan.nodes[0].target_tools == ["document_analyzer", "risk_tool"]
	assert plan.nodes[0].on_insufficient == "block"


@pytest.mark.asyncio
async def test_optional_evidence_policy_does_not_double_count_selected_provider():
	payload = json.dumps({
		"decision": "use_evidence",
		"nodes": [{
			"artifact_type": "evidence_chunks",
			"provider_tool": "document_search",
			"target_tools": ["risk_tool"],
		}],
	})
	planner = ContractBoundEvidencePlanner(language_model_client=_LLM(payload))

	plan = await planner.plan(
		query="what are the risks in this matter?",
		tool_calls=[
			{"name": "document_search", "args": {"query": "risks"}, "id": "call-provider"},
			{"name": "risk_tool", "args": {}, "id": "call-consumer"},
		],
		tools=[_provider(), _optional_consumer()],
		mcp_context=_context(filters={"document_id": "doc-1"}, policy=_policy(max_tool_calls=2)),
	)

	assert plan.status == "planned"
	assert plan.nodes[0].provider_tool == "document_search"


@pytest.mark.asyncio
async def test_optional_evidence_invalid_json_is_named_invalid_not_guessed():
	planner = ContractBoundEvidencePlanner(language_model_client=_LLM("not-json"))

	plan = await planner.plan(
		query="what are the risks in this matter?",
		tool_calls=[{"name": "risk_tool", "args": {}, "id": "call-1"}],
		tools=[_provider(), _optional_consumer()],
		mcp_context=_context(filters={"document_id": "doc-1"}),
	)

	assert plan.status == "planner_invalid"
	assert plan.nodes == []
	assert plan.warnings[0]["code"] == "EVIDENCE_PLANNER_INVALID"


@pytest.mark.asyncio
async def test_optional_evidence_rejects_unknown_provider():
	payload = json.dumps({
		"decision": "use_evidence",
		"nodes": [{
			"artifact_type": "evidence_chunks",
			"provider_tool": "missing_provider",
			"target_tools": ["risk_tool"],
		}],
	})
	planner = ContractBoundEvidencePlanner(language_model_client=_LLM(payload))

	plan = await planner.plan(
		query="what are the risks in this matter?",
		tool_calls=[{"name": "risk_tool", "args": {}, "id": "call-1"}],
		tools=[_provider(), _optional_consumer()],
		mcp_context=_context(filters={"document_id": "doc-1"}),
	)

	assert plan.status == "planner_invalid"
	assert "unavailable provider" in plan.reasons[0]


@pytest.mark.asyncio
async def test_optional_evidence_rejects_over_budget_plan():
	payload = json.dumps({
		"decision": "use_evidence",
		"nodes": [{
			"artifact_type": "evidence_chunks",
			"provider_tool": "document_search",
			"target_tools": ["risk_tool"],
			"budget": {"max_items": 20, "max_tokens": 9000},
		}],
	})
	planner = ContractBoundEvidencePlanner(language_model_client=_LLM(payload))

	plan = await planner.plan(
		query="what are the risks in this matter?",
		tool_calls=[{"name": "risk_tool", "args": {}, "id": "call-1"}],
		tools=[_provider(), _optional_consumer()],
		mcp_context=_context(filters={"document_id": "doc-1"}),
	)

	assert plan.status == "budget_exceeded"
	assert plan.nodes == []


@pytest.mark.asyncio
async def test_explicit_empty_document_ids_do_not_plan_empty_provider_call():
	llm = _LLM("{}")
	planner = ContractBoundEvidencePlanner(language_model_client=llm)

	plan = await planner.plan(
		query="summarize selected documents",
		tool_calls=[{"name": "document_analyzer", "args": {}, "id": "call-1"}],
		tools=[_provider(), _required_consumer()],
		mcp_context=_context(filters={"document_ids": []}),
	)

	assert plan.status == "evidence_unavailable"
	assert plan.nodes == []
	assert plan.blocked == [{
		"artifact_type": "evidence_chunks",
		"target_tool": "document_analyzer",
		"reason": "empty_evidence_scope",
	}]
	assert plan.warnings[0]["code"] == "EVIDENCE_SCOPE_EMPTY"
	assert llm.calls == []


@pytest.mark.asyncio
async def test_explicit_empty_document_ids_skip_optional_evidence_planning():
	llm = _LLM(json.dumps({"decision": "use_evidence", "nodes": [{
		"artifact_type": "evidence_chunks",
		"provider_tool": "document_search",
		"target_tools": ["risk_tool"],
	}]}))
	planner = ContractBoundEvidencePlanner(language_model_client=llm)

	plan = await planner.plan(
		query="what are the risks in this matter?",
		tool_calls=[{"name": "risk_tool", "args": {}, "id": "call-1"}],
		tools=[_provider(), _optional_consumer()],
		mcp_context=_context(filters={"document_ids": []}),
	)

	assert plan.status == "no_evidence_needed"
	assert plan.nodes == []
	assert plan.warnings[0]["code"] == "OPTIONAL_EVIDENCE_SCOPE_EMPTY"
	assert llm.calls == []


@pytest.mark.asyncio
async def test_explicit_empty_document_ids_require_provider_to_support_document_list_scope():
	planner = ContractBoundEvidencePlanner(language_model_client=_LLM("{}"))

	plan = await planner.plan(
		query="summarize selected documents",
		tool_calls=[{"name": "document_analyzer", "args": {}, "id": "call-1"}],
		tools=[_document_id_only_provider(), _required_consumer()],
		mcp_context=_context(filters={"document_ids": []}),
	)

	assert plan.status == "provider_unavailable"
	assert plan.nodes == []
	assert plan.blocked[0]["reason"] == "provider_scope_unsupported"
	assert plan.blocked[0]["excluded_providers"] == [{
		"provider_tool": "document_search",
		"source": "uploaded_documents",
		"scope_mismatch_reason": "missing_document_ids_field",
	}]
	assert plan.warnings[0]["code"] == "PROVIDER_SCOPE_UNSUPPORTED"


@pytest.mark.asyncio
async def test_provider_with_missing_input_schema_is_observable_scope_unsupported():
	planner = ContractBoundEvidencePlanner(language_model_client=_LLM("{}"))

	plan = await planner.plan(
		query="summarize selected documents",
		tool_calls=[{"name": "document_analyzer", "args": {}, "id": "call-1"}],
		tools=[_provider_without_input_schema(), _required_consumer()],
		mcp_context=_context(filters={"document_id": "doc-1"}),
	)

	assert plan.status == "provider_unavailable"
	assert plan.nodes == []
	assert plan.blocked[0]["reason"] == "provider_scope_unsupported"
	assert plan.blocked[0]["excluded_providers"] == [{
		"provider_tool": "document_search",
		"source": "uploaded_documents",
		"scope_mismatch_reason": "missing_input_schema_properties",
	}]
	assert plan.warnings[0]["code"] == "PROVIDER_SCOPE_UNSUPPORTED"


@pytest.mark.asyncio
async def test_optional_evidence_reports_scope_unsupported_provider():
	payload = json.dumps({
		"decision": "use_evidence",
		"nodes": [{
			"artifact_type": "evidence_chunks",
			"provider_tool": "document_search",
			"target_tools": ["risk_tool"],
		}],
	})
	planner = ContractBoundEvidencePlanner(language_model_client=_LLM(payload))

	plan = await planner.plan(
		query="what are the risks in this matter?",
		tool_calls=[{"name": "risk_tool", "args": {}, "id": "call-1"}],
		tools=[_provider_without_input_schema(), _optional_consumer()],
		mcp_context=_context(filters={"document_id": "doc-1"}),
	)

	assert plan.status == "planner_invalid"
	assert "cannot satisfy trusted scope" in plan.reasons[0]
	assert "missing_input_schema_properties" in plan.reasons[0]


def test_blank_document_ids_are_not_concrete_scope_but_explicit_empty_is_scope():
	assert has_concrete_evidence_scope(SimpleNamespace(filters={"document_ids": [" "]})) is False
	assert has_concrete_evidence_scope(SimpleNamespace(filters={"document_ids": []})) is True
	assert has_concrete_evidence_scope(
		SimpleNamespace(filters={}),
		SimpleNamespace(memory={"active_focus": {"focus_type": "project", "project_id": "proj-a"}}),
	) is True


def test_evidence_plan_trace_is_response_safe():
	document_ids = [f"doc-{index}" for index in range(1, 28)]
	plan = EvidencePlan(
		status="planned",
		planning_mode="test",
		nodes=[EvidencePlanNode(
			node_id="ev_1",
			artifact_type="evidence_chunks",
			provider_tool="document_search",
			query="risk",
			scope=EvidenceScope(document_id="doc-scalar", document_ids=document_ids, scope_source="test"),
			budget=EvidenceBudget(max_items=5, max_tokens=1000),
		)],
	)

	trace = plan.to_trace()

	assert trace["nodes"][0]["scope"] == {
		"has_scope": True,
		"scope_source": "test",
		"document_count": 28,
		"document_ids": ["doc-scalar", *document_ids[:24]],
		"document_ids_truncated": True,
		"project_id": None,
		"has_project": False,
		"explicit_empty_document_scope": False,
	}
	assert trace["nodes"][0]["sufficiency"] == {
		"min_items": 1,
		"requires_citations": False,
		"on_insufficient": "degrade",
	}
	assert "doc-25" not in json.dumps(trace)
