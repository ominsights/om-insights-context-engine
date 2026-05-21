"""Deterministic structural grounding guard."""

import re
from typing import Any, Dict, List

from context_engine.grounding.protocols import AnswerGroundingGuardProtocol
from context_engine.grounding.constraints import extract_grounding_constraints
from context_engine.grounding.models import (GroundingAction, GroundingEvaluationInput, GroundingGuardResult,
											 GroundingMode)


class DefaultAnswerGroundingGuard(AnswerGroundingGuardProtocol):
	"""Low-latency structural checks with no external IO or semantic judgment."""

	_DOCUMENT_CLAIM_PATTERNS=(
		r"\bthe\s+(document|agreement|contract|policy|clause|section|order|judgment|notice)\s+(states|says|provides|requires|allows|records|directs|orders)\b",
		r"\baccording\s+to\s+the\s+(document|agreement|contract|policy|order|judgment|notice)\b",
		r"\b(clause|section|article|schedule|annexure|exhibit|page|para|paragraph)\s+[A-Z]?(?:\d+[A-Z]?(?:\.\d+[A-Z]?)*|[A-Z])\b",
		r"\border\s+\d+[A-Z]?\s+rule\s+\d+[A-Z]?\b",
		r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
		r"\b(?:19|20)\d{2}\b",
		r"\b(?:usd|inr|₹|\$|rs\.?)\s?\d",
		r"\b\d+(?:\.\d+)?\s?(?:%|percent)\b",
	)
	_UNCERTAINTY_MARKERS=(
		"not found",
		"not in the provided",
		"not available in the provided",
		"i could not find",
		"i couldn't find",
		"cannot determine",
		"can't determine",
		"available evidence does not",
		"provided context does not",
		"provided evidence does not",
		"evidence provided does not",
		"insufficient evidence",
		"not enough evidence",
		"cannot verify from the evidence",
		"can't verify from the evidence",
	)

	def __init__(self, mode: str = "observation", fail_open: bool = True, max_response_chars: int = 12000):
		self.mode=(mode or "observation").strip().lower()
		self.fail_open=bool(fail_open)
		self.max_response_chars=max(1000, int(max_response_chars or 12000))

	async def evaluate(self, evaluation_input: GroundingEvaluationInput) -> GroundingGuardResult:
		"""Evaluate grounding using only the supplied input snapshot."""
		observed: Dict[str, Any]={}
		failures: List[tuple[str, GroundingAction, str]]=[]

		self._check_zero_evidence(evaluation_input, observed, failures)
		self._check_tool_failure(evaluation_input, observed, failures)
		self._check_scope_mismatch(evaluation_input, observed, failures)
		self._check_no_evidence_claims(evaluation_input, observed, failures)
		self._check_unsupported_response_constraints(evaluation_input, observed, failures)
		self._check_pass2_new_claims(evaluation_input, observed, failures)
		self._check_false_refusal_pass(evaluation_input, observed)

		if failures:
			check_name, action, reason=failures[0]
			return self._result(
				evaluation_input,
				action=action,
				reason=reason,
				failed_checks=[name for name, _action, _reason in failures],
				observed_checks=observed,
			)

		return self._result(
			evaluation_input,
			action=GroundingAction.PASS,
			reason=self._pass_reason(evaluation_input),
			failed_checks=[],
			observed_checks=observed,
		)

	def _check_zero_evidence(
		self,
		input_data: GroundingEvaluationInput,
		observed: Dict[str, Any],
		failures: List[tuple[str, GroundingAction, str]],
	) -> None:
		failed=(
			input_data.grounding_mode == GroundingMode.DOCUMENT_GROUNDED
			and input_data.evidence.usable_evidence_count == 0
		)
		observed["zero_evidence"]={
			"passed": not failed,
			"usable_evidence_count": input_data.evidence.usable_evidence_count,
			"tool_result_count": input_data.evidence.tool_result_count,
		}
		if failed:
			reason="document_grounded_zero_evidence"
			if input_data.evidence.tool_result_count > 0:
				reason="document_grounded_no_usable_evidence"
			failures.append(("zero_evidence", self._action("refuse"), reason))

	def _check_tool_failure(
		self,
		input_data: GroundingEvaluationInput,
		observed: Dict[str, Any],
		failures: List[tuple[str, GroundingAction, str]],
	) -> None:
		active=set(self._normalized_values(input_data.active_tools))
		failed=set(input_data.evidence.failed_tools or [])
		empty=set(input_data.evidence.empty_tools or [])
		required_problem=sorted(active & (failed | empty))
		failed_check=(
			input_data.grounding_mode == GroundingMode.DOCUMENT_GROUNDED
			and bool(required_problem)
			and input_data.evidence.usable_evidence_count == 0
		)
		observed["mode_aware_tool_failure"]={
			"passed": not failed_check,
			"active_problem_tools": required_problem,
			"failed_tools": sorted(failed),
			"empty_tools": sorted(empty),
			"usable_evidence_count": input_data.evidence.usable_evidence_count,
		}
		if failed_check:
			failures.append(("mode_aware_tool_failure", self._action("refuse"), "required_document_tool_failed"))

	def _check_scope_mismatch(
		self,
		input_data: GroundingEvaluationInput,
		observed: Dict[str, Any],
		failures: List[tuple[str, GroundingAction, str]],
	) -> None:
		filters=dict(input_data.filters or {})
		metadata=dict(input_data.evidence.metadata or {})
		expected_projects=self._normalized_values(filters.get("project_id"))
		expected_docs=self._normalized_values(filters.get("document_id")) or self._normalized_values(filters.get("document_ids"))
		actual_projects=set(self._normalized_values(metadata.get("project_ids") or input_data.evidence.project_ids))
		actual_docs=set(self._normalized_values(metadata.get("document_ids") or input_data.evidence.document_ids))
		project_scoped=metadata.get("project_scoped")
		document_scoped=metadata.get("document_scoped")

		reason=None
		if expected_projects:
			if project_scoped is False:
				reason="project_scope_not_applied"
			elif actual_projects and not set(expected_projects).issubset(actual_projects):
				reason="project_scope_mismatch"
			elif project_scoped is None and not actual_projects:
				reason="project_scope_metadata_missing"
		if not reason and expected_docs:
			if document_scoped is False:
				reason="document_scope_not_applied"
			elif actual_docs and not set(expected_docs).issubset(actual_docs):
				reason="document_scope_mismatch"
			elif document_scoped is None and not actual_docs:
				reason="document_scope_metadata_missing"

		observed["scope_mismatch"]={
			"passed": reason is None,
			"reason": reason,
			"expected_project_ids": expected_projects,
			"actual_project_ids": sorted(actual_projects),
			"expected_document_ids": expected_docs,
			"actual_document_ids": sorted(actual_docs),
			"project_scoped": project_scoped,
			"document_scoped": document_scoped,
		}
		if reason:
			failures.append(("scope_mismatch", self._action("qualify"), reason))

	def _check_no_evidence_claims(
		self,
		input_data: GroundingEvaluationInput,
		observed: Dict[str, Any],
		failures: List[tuple[str, GroundingAction, str]],
	) -> None:
		text=self._response_text(input_data)
		has_claim=any(re.search(pattern, text, re.IGNORECASE) for pattern in self._DOCUMENT_CLAIM_PATTERNS)
		failed=input_data.evidence.usable_evidence_count == 0 and has_claim
		observed["no_evidence_claims"]={
			"passed": not failed,
			"has_document_claim_signal": has_claim,
		}
		if failed:
			failures.append(("no_evidence_claims", self._action("qualify"), "document_claims_without_evidence"))

	def _check_unsupported_response_constraints(
		self,
		input_data: GroundingEvaluationInput,
		observed: Dict[str, Any],
		failures: List[tuple[str, GroundingAction, str]],
	) -> None:
		if input_data.grounding_mode != GroundingMode.DOCUMENT_GROUNDED or input_data.evidence.usable_evidence_count == 0:
			observed["unsupported_response_constraints"]={"passed": True, "unsupported": []}
			return
		text=self._response_text(input_data)
		if self._has_uncertainty_marker(text):
			observed["unsupported_response_constraints"]={"passed": True, "unsupported": [], "skipped": "uncertain_answer"}
			return
		response_constraints=extract_grounding_constraints(text)
		evidence_constraints=extract_grounding_constraints(input_data.evidence.evidence_text or "")
		query_constraints=extract_grounding_constraints(input_data.query or "")
		unsupported=sorted(response_constraints - evidence_constraints - query_constraints)
		high_confidence_unsupported=[
			constraint for constraint in unsupported if self._is_high_confidence_unsupported_constraint(constraint)
		]
		failed=bool(high_confidence_unsupported)
		observed["unsupported_response_constraints"]={
			"passed": not failed,
			"unsupported": unsupported,
			"high_confidence_unsupported": high_confidence_unsupported,
		}
		if failed:
			failures.append(
				(
					"unsupported_response_constraints",
					self._action("qualify"),
					"response_constraints_not_in_evidence",
				)
			)

	def _check_pass2_new_claims(
		self,
		input_data: GroundingEvaluationInput,
		observed: Dict[str, Any],
		failures: List[tuple[str, GroundingAction, str]],
	) -> None:
		if not input_data.pass1_response_text:
			observed["pass2_new_claims"]={"passed": True, "introduced_constraints": []}
			return
		pass1_constraints=extract_grounding_constraints(input_data.pass1_response_text)
		final_constraints=extract_grounding_constraints(self._response_text(input_data))
		evidence_constraints=extract_grounding_constraints(input_data.evidence.evidence_text or "")
		introduced=sorted(final_constraints - pass1_constraints - evidence_constraints)
		failed=bool(introduced)
		observed["pass2_new_claims"]={
			"passed": not failed,
			"introduced_constraints": introduced,
		}
		if failed:
			failures.append(("pass2_new_claims", self._action("qualify"), "kb_refinement_new_claims"))

	def _check_false_refusal_pass(self, input_data: GroundingEvaluationInput, observed: Dict[str, Any]) -> None:
		observed["false_refusal_calibration_pass"]={
			"passed": (
				input_data.grounding_mode != GroundingMode.DOCUMENT_GROUNDED
				or (
					input_data.evidence.usable_evidence_count > 0
					and observed.get("scope_mismatch", {}).get("passed", True)
					and observed.get("mode_aware_tool_failure", {}).get("passed", True)
					and observed.get("pass2_new_claims", {}).get("passed", True)
				)
			)
		}

	def _result(
		self,
		input_data: GroundingEvaluationInput,
		*,
		action: GroundingAction,
		reason: str,
		failed_checks: List[str],
		observed_checks: Dict[str, Any],
	) -> GroundingGuardResult:
		action=self._observation_action(action)
		return GroundingGuardResult(
			grounding_mode=input_data.grounding_mode,
			grounding_passed=action == GroundingAction.PASS,
			grounding_action=action,
			grounding_reason=reason,
			failed_checks=failed_checks,
			observed_checks=observed_checks,
		)

	def _action(self, enforcement_action: str) -> GroundingAction:
		if enforcement_action == "refuse":
			return GroundingAction.REFUSE if self.mode == "enforcement" else GroundingAction.WOULD_REFUSE
		if enforcement_action == "qualify":
			return GroundingAction.QUALIFY if self.mode == "enforcement" else GroundingAction.WOULD_QUALIFY
		if enforcement_action == "revalidate_cache":
			return (
				GroundingAction.REVALIDATE_CACHE
				if self.mode == "enforcement"
				else GroundingAction.WOULD_REVALIDATE_CACHE
			)
		return GroundingAction.PASS

	def _observation_action(self, action: GroundingAction) -> GroundingAction:
		if self.mode == "enforcement":
			return action
		if action == GroundingAction.QUALIFY:
			return GroundingAction.WOULD_QUALIFY
		if action == GroundingAction.REFUSE:
			return GroundingAction.WOULD_REFUSE
		if action == GroundingAction.REVALIDATE_CACHE:
			return GroundingAction.WOULD_REVALIDATE_CACHE
		return action

	@staticmethod
	def _normalized_values(value: Any) -> List[str]:
		if value is None:
			return []
		if isinstance(value, str) and "," in value:
			values=value.split(",")
		elif isinstance(value, (list, tuple, set)):
			values=value
		else:
			values=[value]
		seen=set()
		result=[]
		for item in values:
			text=str(item).strip()
			if text and text not in seen:
				seen.add(text)
				result.append(text)
		return result

	def _response_text(self, input_data: GroundingEvaluationInput) -> str:
		return (input_data.final_response_text or "")[:self.max_response_chars]

	def _has_uncertainty_marker(self, text: str) -> bool:
		lower=(text or "").lower()
		return any(marker in lower for marker in self._UNCERTAINTY_MARKERS)

	@staticmethod
	def _is_high_confidence_unsupported_constraint(constraint: str) -> bool:
		"""Return true for numeric/date/id markers that should not appear without evidence."""
		return bool(re.search(r"\d", constraint or ""))

	@staticmethod
	def _pass_reason(input_data: GroundingEvaluationInput) -> str:
		if input_data.grounding_mode == GroundingMode.DOCUMENT_GROUNDED:
			return "document_grounded_evidence_present"
		if input_data.grounding_mode == GroundingMode.KB_GROUNDED:
			return "kb_grounded_no_failures"
		if input_data.grounding_mode == GroundingMode.DRAFTING:
			return "drafting_no_grounding_failures"
		return "general_reasoning_no_grounding_failures"
