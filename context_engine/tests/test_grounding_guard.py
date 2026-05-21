from types import SimpleNamespace

import pytest
from langchain_core.messages import ToolMessage

from context_engine.grounding.default_guard import DefaultAnswerGroundingGuard
from context_engine.grounding.evidence_extractor import GroundingEvidenceExtractor
from context_engine.grounding.mode_deriver import GroundingModeDeriver
from context_engine.models.context_strategy import ContextStrategyTrace
from context_engine.grounding.models import (
	GroundingAction,
	GroundingEvaluationInput,
	GroundingEvidenceSnapshot,
	GroundingGuardResult,
	GroundingMode,
)
from context_engine.models.request import Request


def _request(**overrides):
	data={
		"request_id": "req-ground-1",
		"business_id": "biz-1",
		"user_id": "user-1",
		"session_id": "sess-1",
		"query": "What does the contract say?",
	}
	data.update(overrides)
	return Request(**data)


def _input(**overrides):
	data={
		"request_id": "req-ground-1",
		"business_id": "biz-1",
		"session_id": "sess-1",
		"query": "What does the contract say?",
		"filters": {},
		"active_tools": [],
		"grounding_mode": GroundingMode.GENERAL_REASONING,
		"final_response_text": "General answer.",
		"evidence": GroundingEvidenceSnapshot(),
	}
	data.update(overrides)
	return GroundingEvaluationInput(**data)


def test_mode_derivation_document_filter_wins_over_kb_and_drafting():
	strategy=ContextStrategyTrace(query_type="generative")
	strategy.mark_actual(kb_entries_loaded=2)

	mode=GroundingModeDeriver().derive(
		_request(filters={"project_id": "project-a"}),
		context_strategy=strategy,
		mcp_context=SimpleNamespace(),
	)

	assert mode == GroundingMode.DOCUMENT_GROUNDED


def test_mode_derivation_uses_kb_signal():
	strategy=ContextStrategyTrace()
	strategy.mark_actual(kb_entries_loaded=1)

	assert GroundingModeDeriver().derive(_request(), context_strategy=strategy) == GroundingMode.KB_GROUNDED


def test_mode_derivation_uses_drafting_signal():
	strategy=ContextStrategyTrace(query_type="generative")

	assert GroundingModeDeriver().derive(_request(), context_strategy=strategy) == GroundingMode.DRAFTING


def test_mode_derivation_uses_tool_metadata_categories_without_name_policy():
	mcp_context=SimpleNamespace(
		_tool_stage_summary={"selected_tools": ["some_tool"]},
		tool_metadata_by_name={"some_tool": {"category": "analysis", "provides": ["document_evidence"]}},
	)

	assert GroundingModeDeriver().derive(_request(), mcp_context=mcp_context) == GroundingMode.DOCUMENT_GROUNDED


def test_mode_derivation_reads_nested_mcp_tool_metadata():
	mcp_context=SimpleNamespace(
		_tool_stage_summary={"selected_tools": ["document_search"], "executed_tools": ["document_search"]},
		tool_metadata_by_name={"document_search": {"mcp_tool": {"category": "search", "provides": ["evidence"]}}},
	)

	assert GroundingModeDeriver().derive(_request(), mcp_context=mcp_context) == GroundingMode.DOCUMENT_GROUNDED


def test_mode_derivation_does_not_treat_plain_analysis_tool_as_document_grounded():
	mcp_context=SimpleNamespace(
		_tool_stage_summary={"selected_tools": ["risk_tool"], "executed_tools": ["risk_tool"]},
		tool_metadata_by_name={"risk_tool": {"category": "analysis", "provides": ["risk_assessment"]}},
	)

	assert GroundingModeDeriver().derive(_request(), mcp_context=mcp_context) == GroundingMode.GENERAL_REASONING


def test_mode_derivation_treats_executed_auto_inserted_evidence_as_document_grounded():
	strategy=ContextStrategyTrace(query_type="generative")
	mcp_context=SimpleNamespace(
		_tool_stage_summary={
			"selected_tools": ["draft_generator", "document_search"],
			"executed_tools": ["draft_generator", "document_search"],
			"auto_inserted_tools": ["document_search"],
		},
		tool_metadata_by_name={
			"draft_generator": {"category": "generation", "provides": ["draft"]},
			"document_search": {"mcp_tool": {"category": "search", "provides": ["evidence"]}},
		},
	)

	assert GroundingModeDeriver().derive(_request(), context_strategy=strategy, mcp_context=mcp_context) == GroundingMode.DOCUMENT_GROUNDED


def test_mode_derivation_falls_back_to_general_reasoning():
	assert GroundingModeDeriver().derive(_request()) == GroundingMode.GENERAL_REASONING


def test_evidence_extraction_from_tool_message_json():
	content={
		"success": True,
		"project_scoped": True,
		"project_id": "project-a",
		"document_scoped": True,
		"document_id": "doc-1",
		"data": {
			"raw_chunks": [
				{
					"content": "The contract payment term is net 30.",
					"metadata": {"document_id": "doc-1", "project_id": "project-a", "source_id": "src-1"},
				}
			]
		},
	}
	message=ToolMessage(content=__import__("json").dumps(content), tool_call_id="call-1", name="evidence_tool")

	snapshot=GroundingEvidenceExtractor().extract(
		[message],
		tool_stage_summary={"selected_tools": ["evidence_tool"]},
		request_filters={"project_id": "project-a"},
	)

	assert snapshot.tool_result_count == 1
	assert snapshot.usable_evidence_count == 1
	assert snapshot.project_ids == ["project-a"]
	assert snapshot.document_ids == ["doc-1"]
	assert "net 30" in snapshot.evidence_text
	assert snapshot.metadata["project_scoped"] is True


def test_evidence_extraction_recurses_nested_result_envelopes_for_scope_ids():
	content={
		"tool_name": "document_search",
		"status": "success",
		"data": {
			"success": True,
			"data": {
				"results": [
					{
						"content": "Scoped evidence.",
						"document_id": "doc-1",
						"metadata": {"project_id": "project-a", "source_id": "src-1"},
					}
				]
			},
		},
	}
	message=ToolMessage(content=__import__("json").dumps(content), tool_call_id="call-1", name="document_search")

	snapshot=GroundingEvidenceExtractor().extract([message])

	assert snapshot.document_ids == ["doc-1"]
	assert snapshot.project_ids == ["project-a"]
	assert snapshot.source_ids == ["src-1"]


def test_evidence_extraction_treats_empty_document_search_results_as_no_evidence():
	content={
		"tool_name": "document_search",
		"status": "success",
		"summary": "Found 0 relevant document chunks.",
		"data": {
			"success": True,
			"data": {"results": []},
		},
	}
	message=ToolMessage(content=__import__("json").dumps(content), tool_call_id="call-1", name="document_search")

	snapshot=GroundingEvidenceExtractor().extract(
		[message],
		tool_stage_summary={"selected_tools": ["document_search"]},
	)

	assert snapshot.tool_result_count == 1
	assert snapshot.usable_evidence_count == 0
	assert snapshot.empty_tools == ["document_search"]
	assert "Found 0 relevant" not in snapshot.evidence_text


def test_evidence_extraction_from_cached_dict_plain_text():
	snapshot=GroundingEvidenceExtractor(max_evidence_chars=50).extract(
		[
			{
				"tool_name": "cached_tool",
				"content": "A long cached evidence chunk " * 10,
				"metadata": {"document_id": "doc-2", "document_scoped": True},
			}
		],
		tool_stage_summary={"selected_tools": ["cached_tool"]},
	)

	assert snapshot.usable_evidence_count == 1
	assert snapshot.document_ids == ["doc-2"]
	assert len(snapshot.evidence_text) == 50


@pytest.mark.asyncio
async def test_zero_evidence_document_grounded_would_refuse():
	result=await DefaultAnswerGroundingGuard().evaluate(
		_input(
			grounding_mode=GroundingMode.DOCUMENT_GROUNDED,
			final_response_text="The document states payment is due in 30 days.",
			evidence=GroundingEvidenceSnapshot(tool_result_count=0, usable_evidence_count=0),
		)
	)

	assert result.grounding_action == GroundingAction.WOULD_REFUSE
	assert result.grounding_passed is False
	assert result.grounding_reason == "document_grounded_zero_evidence"


@pytest.mark.asyncio
async def test_optional_empty_tool_does_not_fail_when_other_evidence_exists():
	result=await DefaultAnswerGroundingGuard().evaluate(
		_input(
			grounding_mode=GroundingMode.DOCUMENT_GROUNDED,
			active_tools=[],
			filters={"document_id": "doc-1"},
			final_response_text="The cap is 100.",
			evidence=GroundingEvidenceSnapshot(
				tool_result_count=2,
				usable_evidence_count=1,
				empty_tools=["optional_tool"],
				document_ids=["doc-1"],
				evidence_text="The cap is 100.",
				metadata={"document_scoped": True, "document_ids": ["doc-1"]},
			),
		)
	)

	assert result.grounding_action == GroundingAction.PASS
	assert result.observed_checks["mode_aware_tool_failure"]["passed"] is True


@pytest.mark.asyncio
async def test_required_active_tool_empty_is_recorded_and_ungrounded_without_usable_evidence():
	result=await DefaultAnswerGroundingGuard().evaluate(
		_input(
			grounding_mode=GroundingMode.DOCUMENT_GROUNDED,
			active_tools=["required_tool"],
			evidence=GroundingEvidenceSnapshot(
				tool_result_count=1,
				usable_evidence_count=0,
				empty_tools=["required_tool"],
			),
		)
	)

	assert result.grounding_action == GroundingAction.WOULD_REFUSE
	assert "required_tool" in result.observed_checks["mode_aware_tool_failure"]["active_problem_tools"]


@pytest.mark.asyncio
async def test_scope_mismatch_would_qualify():
	result=await DefaultAnswerGroundingGuard().evaluate(
		_input(
			grounding_mode=GroundingMode.DOCUMENT_GROUNDED,
			filters={"project_id": "project-b"},
			final_response_text="The payment term is net 30.",
			evidence=GroundingEvidenceSnapshot(
				tool_result_count=1,
				usable_evidence_count=1,
				project_ids=["project-a"],
				evidence_text="The payment term is net 30.",
				metadata={"project_scoped": True, "project_ids": ["project-a"]},
			),
		)
	)

	assert result.grounding_action == GroundingAction.WOULD_QUALIFY
	assert result.grounding_reason == "project_scope_mismatch"


@pytest.mark.asyncio
async def test_no_evidence_claim_detection():
	result=await DefaultAnswerGroundingGuard().evaluate(
		_input(
			grounding_mode=GroundingMode.GENERAL_REASONING,
			final_response_text="According to the agreement, clause 4.2 requires renewal in 2026.",
			evidence=GroundingEvidenceSnapshot(tool_result_count=0, usable_evidence_count=0),
		)
	)

	assert result.grounding_action == GroundingAction.WOULD_QUALIFY
	assert result.grounding_reason == "document_claims_without_evidence"


@pytest.mark.asyncio
async def test_pass2_new_claim_detection_uses_hard_constraints():
	result=await DefaultAnswerGroundingGuard().evaluate(
		_input(
			grounding_mode=GroundingMode.KB_GROUNDED,
			pass1_response_text="The agreement mentions ACME and a 100 cap.",
			final_response_text="The agreement mentions ACME and a 100 cap effective in 2027.",
			evidence=GroundingEvidenceSnapshot(usable_evidence_count=1, evidence_text="ACME cap 100"),
		)
	)

	assert result.grounding_action == GroundingAction.WOULD_QUALIFY
	assert result.grounding_reason == "kb_refinement_new_claims"
	assert "2027" in result.observed_checks["pass2_new_claims"]["introduced_constraints"]


@pytest.mark.asyncio
async def test_pass2_new_claim_detection_catches_conservative_entity_additions():
	result=await DefaultAnswerGroundingGuard().evaluate(
		_input(
			grounding_mode=GroundingMode.KB_GROUNDED,
			pass1_response_text="The agreement says payment is due in 30 days.",
			final_response_text="The agreement says payment is due in 30 days by Northstar Holdings LLC.",
			evidence=GroundingEvidenceSnapshot(
				usable_evidence_count=1,
				evidence_text="The agreement says payment is due in 30 days.",
			),
		)
	)

	assert result.grounding_action == GroundingAction.WOULD_QUALIFY
	assert "NORTHSTAR HOLDINGS LLC" in result.observed_checks["pass2_new_claims"]["introduced_constraints"]


@pytest.mark.asyncio
async def test_unsupported_marker_detection_catches_document_reference_numbers():
	result=await DefaultAnswerGroundingGuard().evaluate(
		_input(
			grounding_mode=GroundingMode.DOCUMENT_GROUNDED,
			query="What are the payment and termination terms?",
			final_response_text=(
				"Clause 4.2 requires payment of ₹1,00,000/- by 15/03/2026 "
				"with a 12% penalty under Order 7 Rule 11."
			),
			evidence=GroundingEvidenceSnapshot(
				tool_result_count=1,
				usable_evidence_count=1,
				evidence_text="The agreement says payment is due after invoice receipt.",
			),
		)
	)

	assert result.grounding_action == GroundingAction.WOULD_QUALIFY
	assert result.grounding_reason == "response_constraints_not_in_evidence"
	unsupported=result.observed_checks["unsupported_response_constraints"]["high_confidence_unsupported"]
	assert "₹1,00,000/-" in unsupported
	assert "15/03/2026" in unsupported
	assert "12%" in unsupported
	assert "ORDER 7 RULE 11" in unsupported


@pytest.mark.asyncio
async def test_insufficient_evidence_answer_skips_unsupported_marker_failure():
	result=await DefaultAnswerGroundingGuard().evaluate(
		_input(
			grounding_mode=GroundingMode.DOCUMENT_GROUNDED,
			query="What is the Section 138 notice date?",
			final_response_text=(
				"I cannot verify from the evidence whether the Section 138 notice was issued "
				"on 15/03/2026 or for ₹1,00,000/-."
			),
			evidence=GroundingEvidenceSnapshot(
				tool_result_count=1,
				usable_evidence_count=1,
				evidence_text="The evidence only mentions that a notice was issued.",
			),
		)
	)

	assert result.grounding_action == GroundingAction.PASS
	assert result.observed_checks["unsupported_response_constraints"]["skipped"] == "uncertain_answer"


@pytest.mark.asyncio
async def test_false_refusal_calibration_evidence_present_passes():
	result=await DefaultAnswerGroundingGuard().evaluate(
		_input(
			grounding_mode=GroundingMode.DOCUMENT_GROUNDED,
			filters={"document_id": "doc-1"},
			final_response_text="The document says the payment cap is 100.",
			evidence=GroundingEvidenceSnapshot(
				tool_result_count=1,
				usable_evidence_count=1,
				document_ids=["doc-1"],
				evidence_text="The document says the payment cap is 100.",
				metadata={"document_scoped": True, "document_ids": ["doc-1"]},
			),
		)
	)

	assert result.grounding_action == GroundingAction.PASS
	assert result.grounding_passed is True
	assert result.observed_checks["false_refusal_calibration_pass"]["passed"] is True


def test_grounding_guard_result_round_trip_serialization():
	result=GroundingGuardResult(
		grounding_mode=GroundingMode.DOCUMENT_GROUNDED,
		grounding_passed=True,
		grounding_action=GroundingAction.PASS,
		grounding_reason="document_grounded_evidence_present",
		observed_checks={"x": {"passed": True}},
	)

	assert GroundingGuardResult(**result.model_dump()) == result
