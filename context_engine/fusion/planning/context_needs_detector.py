"""Deterministic detector for optional context loading."""

import re
from typing import Pattern

from context_engine.fusion.protocols import ContextNeedsDetectorProtocol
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

	_FILENAME_PATTERN=re.compile(r"\b[\w.\-]+\.(?:pdf|docx|doc|txt|csv|xlsx|xls|pptx|md)\b", flags=re.I)

	_CROSS_SESSION_PATTERNS: tuple[Pattern[str], ...]=(
		re.compile(r"\blast\s+to\s+last\s+(session|chat|conversation|document|record|item|file|one)\b"),
		re.compile(r"\b(last|previous|prior|earlier)\s+(session|chat|conversation)\b"),
		re.compile(r"\b(last|previous|prior|earlier)\s+(document|record|item|file|one)\b"),
		re.compile(r"\b(previous|prior|last|earlier|before|old)\s+one\b"),
		re.compile(r"\b(last time|previous time|earlier today|earlier this week|previously)\b"),
		re.compile(r"\b(as discussed|as mentioned|as shared)\s+(yesterday|last week|last month|last time|previously)\b"),
		re.compile(r"\b(compare|contrast)\b.{0,80}\b(last|previous|prior|earlier|previously|before)\b"),
		re.compile(r"\b(compare|contrast|match|check)\b.{0,80}\b(previous one|last one|old one|before one|earlier one)\b"),
		re.compile(r"\b(same as|similar to|like)\b.{0,80}\b(last time|last one|previous|prior|earlier|before)\b"),
		re.compile(r"\b(same|similar)\s+(with|like)\s+(previous|prior|last|earlier|before|old)\b"),
		re.compile(r"\b(what|that|this)\s+(we|i)\s+(reviewed|analysed|analyzed|discussed|looked at)\b.{0,80}\b(last time|previously|earlier|before)\b"),
		re.compile(r"\b(as per|as discussed in|as mentioned in)\s+(the\s+)?(last|previous|prior|earlier)\b"),
		re.compile(r"\b(as per|based on|according to|following)\s+(our\s+)?(previous|prior|last|earlier)\s+(discussion|chat|conversation|message|one)\b"),
		re.compile(r"\b(in|from)\s+(our\s+)?(previous|prior|last|earlier)\s+(discussion|chat|conversation)\b"),
		re.compile(r"\b(refer|reference|look back)\s+(to\s+)?(the\s+)?(previous|prior|last|earlier)\s+(discussion|chat|conversation|message|one)\b"),
		re.compile(r"\b(continue|proceed)\b.{0,60}\b(from|with)\s+(the\s+)?(last|previous|prior|earlier)\b"),
	)

	_KB_CANDIDATE_PATTERNS: tuple[Pattern[str], ...]=(
		re.compile(r"\b(template|checklist|style guide|format|formatting|playbook|policy)\b"),
		re.compile(r"\b(sop|standard operating procedure)\b"),
		re.compile(r"\b(precedent|precedents|case brief|briefing note|briefing)\b"),
		re.compile(r"\b(same format|same style|standard format|usual format)\b"),
		re.compile(r"\b(as per|according to)\s+(the\s+)?(template|checklist|style guide|format|playbook|policy)\b"),
		re.compile(r"\b(same|usual|standard)\s+(format|style|template)\s+(only|itself)?\b"),
		re.compile(r"\b(follow|use|apply|keep|make)\b.{0,50}\b(same|usual|standard|our|company)\s+(format|style|template|structure)\b"),
		re.compile(r"\b(use|using|follow|apply|keep|make|draft|write|prepare)\b.{0,80}\b(our|my|firm|company|office|team|usual|standard)\b.{0,40}\b(format|style|template|structure)\b"),
		re.compile(r"\b(format|style|template|structure)\s+(same|only|itself|as before|like before)\b"),
		re.compile(r"\b(as per|based on|according to|following)\s+(our\s+)?(standard|usual|same)\s+(format|style|template|policy|playbook)\b"),
	)

	_FOLLOW_UP_PATTERNS: tuple[Pattern[str], ...]=(
		re.compile(r"\b(tell me more|explain more|expand on|elaborate on|go deeper on)\b"),
		re.compile(r"\b(please|kindly)?\s*(explain|clarify)\s+(in\s+)?(detail|details)\b"),
		re.compile(r"\b(more details?|more info(?:rmation)?)\s+(on|about)\b"),
		re.compile(r"\b(give|share|provide)\s+(more\s+)?(details?|clarity|context)\b"),
		re.compile(r"\b(continue|proceed|go ahead)\s+(with|on)?\s*(this|that|the same|same one|same)\b"),
		re.compile(r"\b(continue|proceed|go ahead)\s+(from\s+)?(there|where we stopped)\b"),
		re.compile(r"\b(based on|from)\s+(what\s+)?(we(?:'ve)?|you(?:'ve)?|i(?:'ve)?)\s+(discussed|reviewed|covered|shared|said)\b"),
		re.compile(r"\b(based on|from)\s+(everything|all\s+that|all)\s+(we(?:'ve)?|you(?:'ve)?|i(?:'ve)?)\s+(discussed|reviewed|covered|looked\s+at|went\s+through)\b"),
		re.compile(r"\b(as discussed|as mentioned|as said|as told|as shared)\s+(earlier|before|above|previously)\b"),
		re.compile(r"\b(as i said|as we said|as you said)\s+(earlier|before|above|previously)\b"),
		re.compile(r"\b(what about|how about|and that|same one|same thing)\b"),
		re.compile(r"\b(confirm|check|verify|recheck)\s+(the\s+)?same\b"),
		re.compile(r"\b(regarding|about)\s+(the\s+)?same\b"),
		re.compile(r"\b(same only|that only)\b"),
		re.compile(r"\b(do the needful|please do needful)\b"),
		re.compile(r"\b(this|that|the same)\s+(document|file|record|case|matter|packet|one)\b"),
		re.compile(r"\b(in|for|about)\s+(this|that|the same)\s+(document|file|record|case|matter|packet|one)\b"),
		re.compile(r"\b(order|timeline|sequence)\s+of\s+events\b.{0,40}\b(this|that|the same)\s+(document|file|record|case|matter|packet|one)\b"),
		re.compile(r"^\s*who\s+are\s+(the\s+)?(parties|people|entities)\s+involved\b"),
		re.compile(r"\bwhat\s+are\s+(their|the)\s+(claims|positions|roles|issues)\b"),
		re.compile(r"^(what|why|how|where|when)\s+(about|else)\b"),
	)

	_COMPARATIVE_PATTERNS: tuple[Pattern[str], ...]=(
		re.compile(r"\b(compare|contrast|difference|differences|versus|vs\.?|similar|same as)\b"),
		re.compile(r"\b(compare|match|check)\s+(with|against)\b"),
		re.compile(r"\b(same with|same like|similar with|different from)\b"),
	)

	_GENERATIVE_PATTERNS: tuple[Pattern[str], ...]=(
		re.compile(r"\b(draft|write|create|generate|prepare|compose|rewrite|redline|summari[sz]e)\b"),
		re.compile(r"\b(summary|summary of findings|memo|email|letter|checklist)\b"),
		re.compile(r"\b(make|do|give|share|provide)\s+(a\s+)?(summary|draft|write[- ]?up|note|response)\b"),
		re.compile(r"\b(use|follow|apply)\b.{0,60}\b(format|style|template|sop|standard operating procedure)\b"),
		re.compile(r"\b(please|kindly)?\s*help\s+(to\s+)?(draft|write|create|generate|prepare|make)\b"),
		re.compile(r"\b(prepare|make)\s+(it|this)\b.{0,60}\b(format|style|summary|draft)\b"),
	)

	_DIRECT_GENERATIVE_COMMAND_PATTERN=re.compile(
		r"^\s*(please|kindly)?\s*(draft|write|create|generate|prepare|compose|rewrite|redline|summari[sz]e|make)\b"
	)

	_ANALYTICAL_PATTERNS: tuple[Pattern[str], ...]=(
		re.compile(r"\b(analyze|analyse|assess|evaluate|review|identify|explain|risk|risks|issue|issues)\b"),
		re.compile(r"\b(red flag|red flags|implication|implications|exposure)\b"),
		re.compile(r"\b(check|verify|confirm|recheck|validate|see)\s+(if|whether|that)\b"),
		re.compile(r"\b(tell|say)\s+(me\s+)?(the\s+)?(issue|issues|problem|problems|risk|risks)\b"),
		re.compile(r"\b(please|kindly)?\s*help\s+(to\s+)?(check|review|verify|confirm|explain|analyse|analyze)\b"),
		re.compile(r"\b(check|review|verify|confirm|validate)\s+and\s+revert\b"),
		re.compile(r"\b(please|kindly)\s+(check|verify|confirm|review|validate)\b"),
	)

	_CONVERSATIONAL_PATTERNS: tuple[Pattern[str], ...]=(
		re.compile(r"^\s*(hi|hello|hey|yo|help|help me)\s*[!.?]*\s*$"),
		re.compile(r"^\s*(say|reply|respond)(\s+with)?\s+(hi|hello|hey)\b.*$"),
		re.compile(r"^\s*(what can you do|how can you help|show me what you can do)\s*[!.?]*\s*$"),
	)

	def __init__(self, *, cross_session_enabled: bool=True, kb_candidate_detection_enabled: bool=True) -> None:
		self.cross_session_enabled=cross_session_enabled
		self.kb_candidate_detection_enabled=kb_candidate_detection_enabled

	def detect(self, request: Request) -> ContextPlan:
		query=(request.query or "").lower()
		filters=getattr(request, "filters", None) or {}
		reasons: list[str]=[]

		is_document_scoped=(
			bool(filters.get("document_id") or filters.get("project_id"))
			or self._has_document_ids(filters.get("document_ids"))
			or bool(self._FILENAME_PATTERN.search(query))
		)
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
		should_refine_with_llm=self._should_refine_with_llm(query_type=query_type,
															candidate_kb_needed=candidate_kb_needed)
		if should_refine_with_llm:
			reasons.append("llm_refinement_candidate")
		layout_hint, evidence_budget_pct, history_budget_pct, kb_budget_pct=self._plan_budget(
			query_type=query_type,
			candidate_kb_needed=candidate_kb_needed,
		)

		needs=ContextPlan(
			needs_cross_session=needs_cross_session,
			is_document_scoped=is_document_scoped,
			candidate_kb_needed=candidate_kb_needed,
			should_refine_with_llm=should_refine_with_llm,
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
			should_refine_with_llm=needs.should_refine_with_llm,
			query_type=needs.query_type,
			layout_hint=needs.layout_hint,
			reasons=needs.reasons,
		)
		return needs

	@staticmethod
	def _has_document_ids(value: object) -> bool:
		if value is None:
			return False
		if isinstance(value, (list, tuple, set)):
			return any(str(item or "").strip() for item in value)
		return bool(str(value or "").strip())

	def _classify_query(self, query: str, needs_cross_session: bool) -> QueryType:
		"""Classify query shape using high-precision deterministic signals."""
		for pattern in self._CONVERSATIONAL_PATTERNS:
			if pattern.search(query):
				return "conversational"

		if needs_cross_session:
			return "comparative"

		if self._DIRECT_GENERATIVE_COMMAND_PATTERN.search(query):
			return "generative"

		for pattern in self._FOLLOW_UP_PATTERNS:
			if pattern.search(query):
				return "follow_up"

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

	@staticmethod
	def _should_refine_with_llm(*, query_type: QueryType, candidate_kb_needed: bool) -> bool:
		"""Gate optional LLM refinement to queries likely to benefit from memory-aware interpretation."""
		return (
			query_type in ("follow_up", "comparative")
			or candidate_kb_needed
		)

	def _plan_budget(self, *, query_type: QueryType, candidate_kb_needed: bool) -> tuple[LayoutHint, float, float, float]:
		"""Return a conservative first-pass layout and budget plan."""
		if query_type == "conversational":
			layout_hint="minimal"
			evidence_budget_pct=0.10
			history_budget_pct=0.05
			kb_budget_pct=0.05
		elif query_type == "factual":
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
