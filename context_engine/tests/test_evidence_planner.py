import json
from types import SimpleNamespace

import pytest

from context_engine.evidence.planner import ContractBoundEvidencePlanner


class _PlannerLLM:
	def __init__(self, payload):
		self.payload = payload
		self.messages = None

	async def ainvoke(self, messages):
		self.messages = messages
		content = self.payload if isinstance(self.payload, str) else json.dumps(self.payload)
		return SimpleNamespace(content=content)


def _tool(name, metadata):
	return SimpleNamespace(name=name, metadata={"mcp_tool": metadata})


def _context(*, filters=None, active_focus=None):
	return SimpleNamespace(
		request=SimpleNamespace(
			query="review this matter",
			filters=filters or {},
			metadata={"document_scope_origin": "explicit_user_selection"},
			domain="legal",
		),
		policy=None,
		memory={"active_focus": active_focus} if active_focus else {},
	)


def _provider():
	return _tool(
		"document_search",
		{
			"category": "retrieval",
			"side_effect": "read",
			"provides": ["evidence_chunks"],
			"input_schema": {"properties": {"query": {}, "document_id": {}, "document_ids": {}, "limit": {}}},
			"output_artifacts": {"evidence_chunks": {"source_id": "uploaded_documents"}},
		},
	)


def _required_consumer():
	return _tool(
		"document_analyzer",
		{
			"requires": ["evidence_chunks"],
			"input_contract": {"accepted_context": {
				"evidence_chunks": {"mode": "required", "max_items": 8, "max_tokens": 4000}
			}},
		},
	)


def _optional_consumer():
	return _tool(
		"risk_tool",
		{
			"requires": [],
			"input_contract": {"accepted_context": {
				"evidence_chunks": {"mode": "optional_when_scoped", "max_items": 6, "max_tokens": 3000}
			}},
		},
	)


@pytest.mark.asyncio
async def test_required_evidence_is_planned_deterministically_with_scope():
	planner = ContractBoundEvidencePlanner(language_model_client=None)

	plan = await planner.plan(
		query="summarize selected order",
		tool_calls=[{"name": "document_analyzer", "args": {"query": "summarize selected order"}, "id": "call-1"}],
		tools=[_provider(), _required_consumer()],
		mcp_context=_context(filters={"document_id": "doc-123"}),
	)

	assert plan.status == "planned"
	assert plan.planning_mode == "deterministic_contract"
	assert len(plan.nodes) == 1
	assert plan.nodes[0].provider_tool == "document_search"
	assert plan.nodes[0].required is True
	assert plan.nodes[0].scope.document_id == "doc-123"
	assert plan.nodes[0].budget.max_items == 8
	assert plan.nodes[0].budget.max_tokens == 4000


@pytest.mark.asyncio
async def test_required_evidence_without_scope_returns_explicit_degradation():
	planner = ContractBoundEvidencePlanner(language_model_client=None)

	plan = await planner.plan(
		query="summarize the order",
		tool_calls=[{"name": "document_analyzer", "args": {"query": "summarize the order"}, "id": "call-1"}],
		tools=[_provider(), _required_consumer()],
		mcp_context=_context(),
	)

	assert plan.status == "scope_required"
	assert plan.nodes == []
	assert plan.blocked == [{
		"artifact_type": "evidence_chunks",
		"target_tool": "document_analyzer",
		"reason": "scope_required",
	}]
	assert plan.warnings[0]["code"] == "SCOPE_REQUIRED"


@pytest.mark.asyncio
async def test_optional_evidence_uses_strict_llm_plan_when_scoped():
	llm = _PlannerLLM({
		"decision": "use_evidence",
		"reason": "Scoped matter risk should use selected order evidence",
		"nodes": [{
			"artifact_type": "evidence_chunks",
			"provider_tool": "document_search",
			"target_tools": ["risk_tool"],
			"query": "compliance risks from selected order",
			"budget": {"max_items": 4, "max_tokens": 2000, "timeout_ms": 5000},
			"confidence": 0.82,
			"reason": "Need scoped document facts",
		}],
	})
	planner = ContractBoundEvidencePlanner(language_model_client=llm)

	plan = await planner.plan(
		query="what are risks in this matter?",
		tool_calls=[{"name": "risk_tool", "args": {"query": "what are risks in this matter?"}, "id": "call-1"}],
		tools=[_provider(), _optional_consumer()],
		mcp_context=_context(filters={"document_ids": ["doc-a", "doc-b"]}),
	)

	assert plan.status == "planned"
	assert plan.planning_mode == "hybrid_llm_validated"
	assert len(plan.nodes) == 1
	assert plan.nodes[0].required is False
	assert plan.nodes[0].target_tools == ["risk_tool"]
	assert plan.nodes[0].query == "compliance risks from selected order"
	assert plan.nodes[0].scope.document_ids == ["doc-a", "doc-b"]


@pytest.mark.asyncio
async def test_optional_evidence_rejects_invented_provider():
	llm = _PlannerLLM({
		"decision": "use_evidence",
		"reason": "Invented source",
		"nodes": [{
			"artifact_type": "evidence_chunks",
			"provider_tool": "made_up_provider",
			"target_tools": ["risk_tool"],
			"query": "risk",
		}],
	})
	planner = ContractBoundEvidencePlanner(language_model_client=llm)

	plan = await planner.plan(
		query="what are risks in this matter?",
		tool_calls=[{"name": "risk_tool", "args": {"query": "what are risks in this matter?"}, "id": "call-1"}],
		tools=[_provider(), _optional_consumer()],
		mcp_context=_context(filters={"document_id": "doc-123"}),
	)

	assert plan.status == "planner_invalid"
	assert "unavailable provider" in plan.reasons[0]


@pytest.mark.asyncio
async def test_optional_evidence_honors_no_evidence_needed_decision():
	llm = _PlannerLLM({"decision": "no_evidence_needed", "reason": "General legal risk framing"})
	planner = ContractBoundEvidencePlanner(language_model_client=llm)

	plan = await planner.plan(
		query="what are common eviction risks?",
		tool_calls=[{"name": "risk_tool", "args": {"query": "what are common eviction risks?"}, "id": "call-1"}],
		tools=[_provider(), _optional_consumer()],
		mcp_context=_context(filters={"document_id": "doc-123"}),
	)

	assert plan.status == "no_evidence_needed"
	assert plan.nodes == []
	assert plan.reasons == ["General legal risk framing"]
