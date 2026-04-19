"""Deterministic detector for optional context loading."""

import re
from typing import Pattern

from context_engine.core.interfaces import ContextNeedsDetectorProtocol
from context_engine.models.context_strategy import ContextPlan, LayoutHint, QueryType
from context_engine.models.request import Request
from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("context-engine.context-needs")


class DeterministicContextNeedsDetector(ContextNeedsDetectorProtocol):
	"""
	Decides optional context needs before Step 5 does expensive work.

	The first version is deliberately deterministic and high-precision. It
	keeps cross-session memory off the critical path unless the user asks for
	comparison or recall across earlier work.
	"""

	_CROSS_SESSION_PATTERNS: tuple[Pattern[str], ...]=(
		re.compile(r"\blast\s+to\s+last\s+(session|chat|conversation|document|agreement|contract|matter|case|file|one)\b"),
		re.compile(r"\b(last|previous|prior|earlier)\s+(session|chat|conversation)\b"),
		re.compile(r"\b(last|previous|prior|earlier)\s+(document|agreement|contract|matter|case|file)\b"),
		re.compile(r"\b(last time|previous time|earlier today|earlier this week|previously)\b"),
		re.compile(r"\b(compare|contrast)\b.{0,80}\b(last|previous|prior|earlier|previously|before)\b"),
		re.compile(r"\b(same as|similar to|like)\b.{0,80}\b(last time|last one|previous|prior|earlier|before)\b"),
		re.compile(r"\b(what|that|this)\s+(we|i)\s+(reviewed|analysed|analyzed|discussed|looked at)\b.{0,80}\b(last time|previously|earlier|before)\b"),
		re.compile(r"\b(as per|as discussed in|as mentioned in)\s+(the\s+)?(last|previous|prior|earlier)\b"),
	)

	_KB_CANDIDATE_PATTERNS: tuple[Pattern[str], ...]=(
		re.compile(r"\b(template|checklist|style guide|format|formatting|playbook|policy)\b"),
		re.compile(r"\b(same format|same style|standard format|usual format)\b"),
		re.compile(r"\b(as per|according to)\s+(the\s+)?(template|checklist|style guide|format|playbook|policy)\b"),
		re.compile(r"\b(same|usual|standard)\s+(format|style|template)\s+(only|itself)?\b"),
	)

	_FOLLOW_UP_PATTERNS: tuple[Pattern[str], ...]=(
		re.compile(r"\b(tell me more|explain more|expand on|elaborate on|go deeper on)\b"),
		re.compile(r"\b(more details?|more info(?:rmation)?)\s+(on|about)\b"),
		re.compile(r"\b(continue|proceed)\s+(with|on)\s+(this|that|the same|same one)\b"),
		re.compile(r"\b(as discussed|as mentioned|as said)\s+(earlier|before|above|previously)\b"),
		re.compile(r"\b(what about|how about|and that|same one|same thing)\b"),
		re.compile(r"^(what|why|how|where|when)\s+(about|else)\b"),
	)

	_COMPARATIVE_PATTERNS: tuple[Pattern[str], ...]=(
		re.compile(r"\b(compare|contrast|difference|differences|versus|vs\.?|similar|same as)\b"),
	)

	_GENERATIVE_PATTERNS: tuple[Pattern[str], ...]=(
		re.compile(r"\b(draft|write|create|generate|prepare|compose|rewrite|redline)\b"),
		re.compile(r"\b(summary of findings|memo|email|letter|checklist)\b"),
	)

	_ANALYTICAL_PATTERNS: tuple[Pattern[str], ...]=(
		re.compile(r"\b(analyze|analyse|assess|evaluate|review|identify|explain|risk|risks|issue|issues)\b"),
		re.compile(r"\b(red flag|red flags|implication|implications|exposure)\b"),
	)

	def __init__(self, *, cross_session_enabled: bool=True, kb_candidate_detection_enabled: bool=True) -> None:
		self.cross_session_enabled=cross_session_enabled
		self.kb_candidate_detection_enabled=kb_candidate_detection_enabled

	def detect(self, request: Request) -> ContextPlan:
		query=(request.query or "").lower()
		filters=getattr(request, "filters", None) or {}
		reasons: list[str]=[]

		is_document_scoped=bool(filters.get("document_id"))
		if is_document_scoped:
			reasons.append("document_scoped")

		needs_cross_session=False
		if self.cross_session_enabled:
			for pattern in self._CROSS_SESSION_PATTERNS:
				if pattern.search(query):
					needs_cross_session=True
					reasons.append("explicit_cross_session_reference")
					break

		candidate_kb_needed=False
		if self.kb_candidate_detection_enabled:
			for pattern in self._KB_CANDIDATE_PATTERNS:
				if pattern.search(query):
					candidate_kb_needed=True
					reasons.append("kb_candidate_reference")
					break

		query_type=self._classify_query(query, needs_cross_session)
		if query_type != "unknown":
			reasons.append(f"query_type:{query_type}")
		layout_hint, evidence_budget_pct, history_budget_pct, kb_budget_pct=self._plan_budget(
			query_type=query_type,
			candidate_kb_needed=candidate_kb_needed,
		)

		needs=ContextPlan(
			needs_cross_session=needs_cross_session,
			is_document_scoped=is_document_scoped,
			candidate_kb_needed=candidate_kb_needed,
			query_type=query_type,
			layout_hint=layout_hint,
			evidence_budget_pct=evidence_budget_pct,
			history_budget_pct=history_budget_pct,
			kb_budget_pct=kb_budget_pct,
			reasons=reasons,
		)
		logger.debug(
			"Context needs detected",
			business_id=request.business_id,
			session_id=request.session_id,
			needs_cross_session=needs.needs_cross_session,
			is_document_scoped=needs.is_document_scoped,
			candidate_kb_needed=needs.candidate_kb_needed,
			query_type=needs.query_type,
			layout_hint=needs.layout_hint,
			reasons=needs.reasons,
		)
		return needs

	def _classify_query(self, query: str, needs_cross_session: bool) -> QueryType:
		"""Classify query shape using high-precision deterministic signals."""
		for pattern in self._FOLLOW_UP_PATTERNS:
			if pattern.search(query):
				return "follow_up"

		if needs_cross_session:
			return "comparative"

		for pattern in self._COMPARATIVE_PATTERNS:
			if pattern.search(query):
				return "comparative"

		for pattern in self._GENERATIVE_PATTERNS:
			if pattern.search(query):
				return "generative"

		for pattern in self._ANALYTICAL_PATTERNS:
			if pattern.search(query):
				return "analytical"

		return "factual"

	def _plan_budget(self, *, query_type: QueryType, candidate_kb_needed: bool) -> tuple[LayoutHint, float, float, float]:
		"""Return a conservative first-pass layout and budget plan."""
		if query_type == "factual":
			layout_hint: LayoutHint="evidence_first"
			evidence_budget_pct=0.70
			history_budget_pct=0.10
			kb_budget_pct=0.10
		elif query_type == "comparative":
			layout_hint="brief_plus_evidence"
			evidence_budget_pct=0.55
			history_budget_pct=0.15
			kb_budget_pct=0.10
		elif query_type == "generative":
			layout_hint="brief_plus_evidence"
			evidence_budget_pct=0.45
			history_budget_pct=0.20
			kb_budget_pct=0.25
		elif query_type == "follow_up":
			layout_hint="standard"
			evidence_budget_pct=0.50
			history_budget_pct=0.30
			kb_budget_pct=0.10
		else:
			layout_hint="brief_plus_evidence"
			evidence_budget_pct=0.60
			history_budget_pct=0.15
			kb_budget_pct=0.10

		if candidate_kb_needed and kb_budget_pct < 0.20:
			kb_budget_pct=0.20
			evidence_budget_pct=max(0.35, evidence_budget_pct - 0.10)

		return layout_hint, evidence_budget_pct, history_budget_pct, kb_budget_pct
