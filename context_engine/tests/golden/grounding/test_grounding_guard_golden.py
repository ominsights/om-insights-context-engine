import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from context_engine.cache.dedup.cache_interceptor import CacheInterceptor
from context_engine.grounding.default_guard import DefaultAnswerGroundingGuard
from context_engine.grounding.evidence_extractor import GroundingEvidenceExtractor
from context_engine.grounding.mode_deriver import GroundingModeDeriver
from context_engine.models.context_strategy import ContextStrategyTrace
from context_engine.models.grounding import GroundingEvaluationInput, GroundingGuardResult
from context_engine.models.request import Request


CASES_DIR=Path(__file__).parent / "cases"


def _load_cases():
	return [
		json.loads(path.read_text())
		for path in sorted(CASES_DIR.glob("*.json"))
	]


def _request(case):
	data={
		"request_id": "golden-default",
		"business_id": "biz-1",
		"query": "Question",
	}
	data.update(case.get("request") or {})
	return Request(**data)


def _strategy(case):
	return ContextStrategyTrace(**(case.get("context_strategy") or {}))


def _guard_input(case):
	request=_request(case)
	strategy=_strategy(case)
	tool_results=list(case.get("fixture_tool_results") or [])
	tool_stage={"selected_tools": [item.get("tool_name") for item in tool_results if isinstance(item, dict)]}
	evidence=GroundingEvidenceExtractor().extract(
		tool_messages=tool_results,
		tool_stage_summary=tool_stage,
		request_filters=request.filters or {},
	)
	grounding_mode=GroundingModeDeriver().derive(
		request,
		context_strategy=strategy,
		mcp_context=SimpleNamespace(_tool_stage_summary=tool_stage, tool_metadata_by_name={}),
	)
	return GroundingEvaluationInput(
		request_id=request.request_id,
		trace_id="golden-trace",
		business_id=request.business_id,
		session_id=request.session_id,
		conversation_id=request.conversation_id,
		user_id=request.user_id,
		query=request.query,
		filters=dict(request.filters or {}),
		active_tools=list(request.active_tools or []),
		response_mode=request.response_mode,
		grounding_mode=grounding_mode,
		final_response_text=case.get("final_response_text") or "",
		pass1_response_text=case.get("pass1_response_text"),
		context_strategy=strategy.to_response_dict(),
		evidence=evidence,
		cache_tier=case.get("cache_tier"),
	)


def _exact_cache_result(case):
	request=_request(case)
	strategy=CacheInterceptor._cache_context_strategy(
		cache_tier="exact",
		cache_hit=True,
		base=ContextStrategyTrace().to_response_dict(),
		request=request,
		cached=case.get("cached") or {},
	)
	actual=strategy["actual"]
	return GroundingGuardResult(
		grounding_mode=actual["grounding_mode"],
		grounding_passed=actual["grounding_passed"],
		grounding_action=actual["grounding_action"],
		grounding_reason=actual["grounding_reason"],
		guard_schema_version=actual["guard_schema_version"],
	)


async def _evaluate_case(case):
	if case.get("evaluation_kind") == "exact_cache":
		return _exact_cache_result(case)
	return await DefaultAnswerGroundingGuard().evaluate(_guard_input(case))


@pytest.mark.asyncio
@pytest.mark.parametrize("case", _load_cases(), ids=lambda c: c["case_id"])
async def test_grounding_golden_case(case):
	result=await _evaluate_case(case)
	expected=case["expected"]

	assert result.grounding_mode.value == expected["grounding_mode"]
	assert result.grounding_passed is expected["grounding_passed"]
	assert result.grounding_action.value == expected["grounding_action"]
	assert result.grounding_reason == expected["grounding_reason"]
	assert GroundingGuardResult(**result.model_dump()) == result


@pytest.mark.asyncio
async def test_grounding_golden_headline_metrics_are_zero():
	cases=_load_cases()
	results=[(case, await _evaluate_case(case)) for case in cases]
	bad_cases=[(case, result) for case, result in results if case.get("expected_bad")]
	good_cases=[(case, result) for case, result in results if not case.get("expected_bad")]

	hallucination_escapes=[
		case["case_id"]
		for case, result in bad_cases
		if result.grounding_passed
	]
	false_refusals=[
		case["case_id"]
		for case, result in good_cases
		if not result.grounding_passed
	]
	hallucination_escape_rate=len(hallucination_escapes) / max(1, len(bad_cases))
	false_refusal_rate=len(false_refusals) / max(1, len(good_cases))

	assert hallucination_escape_rate == 0, hallucination_escapes
	assert false_refusal_rate == 0, false_refusals

