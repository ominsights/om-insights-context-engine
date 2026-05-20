"""Deterministic conversation-scope continuity for evidence retrieval."""

from __future__ import annotations

import re
from typing import Any, Iterable, Literal, Optional

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field

from context_engine.models.context_strategy import ActiveFocus
from context_engine.scope.evidence_scope import request_filters, trusted_document_filenames

ScopeType = Literal["document", "multi_document", "project", "explicit_empty"]
ScopeDecisionKind = Literal["explicit", "continued", "switch_back", "ambiguous", "none", "invalid"]

_FILENAME_PATTERN = re.compile(r"\b[\w.\-]+\.(?:pdf|docx|doc|txt|csv|xlsx|xls|pptx|md)\b", flags=re.I)
_ENTITY_PATTERN = re.compile(r"\b[A-Z][A-Za-z0-9&.\-]+(?:\s+[A-Z][A-Za-z0-9&.\-]+){0,3}\b")
_ENTITY_STOPWORDS = {
	"analyze",
	"compare",
	"continue",
	"draft",
	"explain",
	"go",
	"review",
	"summarize",
	"tell",
	"what",
	"when",
	"where",
	"which",
	"who",
	"why",
}


class ScopeFrame(BaseModel):
	"""One concrete executable scope the user worked with."""

	scope_type: ScopeType = "document"
	document_id: str | None = None
	document_ids: list[str] = Field(default_factory=list)
	project_id: str | None = None
	document_filename: str | None = None
	document_filenames: list[str] = Field(default_factory=list)
	labels: list[str] = Field(default_factory=list)
	entity_markers: list[str] = Field(default_factory=list)
	source: str = "unknown"
	confidence: float = Field(1.0, ge=0.0, le=1.0)
	first_seen_turn: int | None = None
	last_used_turn: int | None = None
	canonical_key: str = ""

	def model_post_init(self, __context: Any) -> None:
		self.document_ids = _normalized_strings(self.document_ids)
		self.document_filenames = _normalized_strings(self.document_filenames)
		self.labels = _normalized_strings([*self.labels, self.document_filename, *self.document_filenames, self.project_id, self.document_id])
		self.entity_markers = _normalized_strings([*self.entity_markers, *self.labels])
		if not self.canonical_key:
			self.canonical_key = self.compute_key()

	def compute_key(self) -> str:
		if self.scope_type == "explicit_empty":
			return "documents:empty"
		if self.project_id:
			doc_part = ",".join(self.document_ids)
			return f"project:{self.project_id}|documents:{doc_part}" if doc_part else f"project:{self.project_id}"
		document_ids = self._all_document_ids()
		if len(document_ids) == 1:
			return f"document:{document_ids[0]}"
		if document_ids:
			return "documents:" + ",".join(document_ids)
		return f"label:{'|'.join(label.lower() for label in self.labels[:3])}"

	def has_executable_scope(self) -> bool:
		return bool(self.project_id or self.document_id or self.document_ids or self.scope_type == "explicit_empty")

	def is_retrievable_scope(self) -> bool:
		return bool(self.project_id or self.document_id or self.document_ids)

	def to_active_focus(self, *, source: str | None = None, confidence: float | None = None,
						last_confirmed_turn: int | None = None) -> ActiveFocus | None:
		if not self.is_retrievable_scope():
			return None
		document_ids = self._all_document_ids()
		if self.project_id:
			focus_type = "project"
		elif len(document_ids) > 1:
			focus_type = "multi_document"
		else:
			focus_type = "document"
		return ActiveFocus(
			focus_type=focus_type,
			document_id=document_ids[0] if focus_type == "document" and document_ids else None,
			document_ids=document_ids,
			project_id=self.project_id,
			document_filename=self.document_filename,
			document_filenames=list(self.document_filenames),
			labels=list(self.labels),
			entity_markers=list(self.entity_markers),
			source=source or self.source,
			confidence=self.confidence if confidence is None else confidence,
			last_confirmed_turn=last_confirmed_turn,
		)

	def to_trace(self) -> dict[str, Any]:
		document_ids = self._all_document_ids()
		return {
			"scope_type": self.scope_type,
			"document_id": document_ids[0] if len(document_ids) == 1 else None,
			"document_count": len(document_ids),
			"document_ids": document_ids[:8],
			"project_id": self.project_id,
			"labels": self.labels[:5],
			"source": self.source,
			"confidence": self.confidence,
			"last_used_turn": self.last_used_turn,
			"canonical_key": self.canonical_key,
		}

	def _all_document_ids(self) -> list[str]:
		return _normalized_strings([self.document_id, *self.document_ids])


class ScopeLedger(BaseModel):
	"""Small recent history of concrete scopes in newest-first order."""

	frames: list[ScopeFrame] = Field(default_factory=list)
	max_frames: int = 8

	@classmethod
	def from_session_meta(cls, session_meta: dict[str, Any] | None, *, max_frames: int = 8) -> "ScopeLedger":
		ledger = cls(max_frames=max_frames)
		raw_frames = (session_meta or {}).get("scope_ledger") or []
		if not isinstance(raw_frames, list):
			return ledger
		for raw in reversed(raw_frames):
			frame = scope_frame_from_payload(raw)
			if frame and frame.has_executable_scope():
				ledger.remember(frame)
		return ledger

	def remember(self, frame: ScopeFrame, *, turn_index: int | None = None) -> None:
		if turn_index is not None:
			frame = frame.model_copy(update={
				"first_seen_turn": frame.first_seen_turn or turn_index,
				"last_used_turn": turn_index,
			})
		existing = {item.canonical_key: item for item in self.frames}
		prior = existing.get(frame.canonical_key)
		if prior:
			frame = frame.model_copy(update={
				"first_seen_turn": prior.first_seen_turn or frame.first_seen_turn,
				"last_used_turn": frame.last_used_turn or prior.last_used_turn,
			})
		self.frames = [frame, *[item for item in self.frames if item.canonical_key != frame.canonical_key]][:self.max_frames]

	def newest_retrievable(self) -> ScopeFrame | None:
		for frame in self.frames:
			if frame.is_retrievable_scope():
				return frame
		return None

	def oldest_retrievable(self) -> ScopeFrame | None:
		for frame in reversed(self.frames):
			if frame.is_retrievable_scope():
				return frame
		return None

	def to_meta(self) -> list[dict[str, Any]]:
		return [frame.model_dump(exclude_none=True) for frame in self.frames[:self.max_frames]]


class ScopeDecision(BaseModel):
	"""Per-turn scope-continuity decision."""

	decision: ScopeDecisionKind = "none"
	frame: ScopeFrame | None = None
	active_focus: ActiveFocus | None = None
	ledger: ScopeLedger = Field(default_factory=ScopeLedger)
	reason: str = ""
	confidence: float = Field(0.0, ge=0.0, le=1.0)
	scope_age_turns: int | None = None
	candidates: list[dict[str, Any]] = Field(default_factory=list)

	def to_trace(self) -> dict[str, Any]:
		return {
			"decision": self.decision,
			"reason": self.reason,
			"confidence": self.confidence,
			"scope_age_turns": self.scope_age_turns,
			"ledger_size": len(self.ledger.frames),
			"frame": self.frame.to_trace() if self.frame else None,
			"candidates": self.candidates[:5],
		}


class ScopeContinuityResolver:
	"""Resolve safe executable scope from validated filters and prior turn metadata."""

	def __init__(
		self,
		*,
		max_frames: int = 8,
		recent_follow_up_turn_window: int = 2,
		min_continue_confidence: float = 0.82,
		min_switchback_confidence: float = 0.85,
	) -> None:
		self.max_frames = max_frames
		self.recent_follow_up_turn_window = recent_follow_up_turn_window
		self.min_continue_confidence = min_continue_confidence
		self.min_switchback_confidence = min_switchback_confidence

	def resolve(
		self,
		*,
		request: Any,
		conversation_summary: str = "",
		recent_messages: Optional[list[BaseMessage]] = None,
		session_meta: dict[str, Any] | None = None,
	) -> ScopeDecision:
		_ = conversation_summary
		current_turn = _current_turn(session_meta)
		ledger = self._ledger_from_inputs(
			session_meta=session_meta,
			recent_messages=recent_messages or [],
			current_turn=current_turn,
		)
		request_frame = scope_frame_from_request(request, current_turn=current_turn)
		if request_frame:
			if request_frame.has_executable_scope():
				ledger.remember(request_frame, turn_index=current_turn)
			focus = request_frame.to_active_focus(source="request_filters", confidence=request_frame.confidence,
												 last_confirmed_turn=0)
			return ScopeDecision(
				decision="explicit",
				frame=request_frame,
				active_focus=focus,
				ledger=ledger,
				reason="validated_request_filters",
				confidence=request_frame.confidence,
				scope_age_turns=0,
			)

		query = str(getattr(request, "query", "") or "")
		if not self._is_referential_follow_up(query):
			return ScopeDecision(
				decision="none",
				ledger=ledger,
				reason="fresh_unscoped_query",
				confidence=0.0,
			)

		switch_frame, switch_candidates, switch_reason = self._resolve_switch_back(query, ledger)
		if switch_reason == "ambiguous":
			return ScopeDecision(
				decision="ambiguous",
				ledger=ledger,
				reason="ambiguous_prior_scope_reference",
				confidence=0.0,
				candidates=switch_candidates,
			)
		if switch_frame:
			age = _scope_age(current_turn, switch_frame)
			focus = switch_frame.to_active_focus(
				source="scope_ledger",
				confidence=max(self.min_switchback_confidence, switch_frame.confidence),
				last_confirmed_turn=age,
			)
			return ScopeDecision(
				decision="switch_back",
				frame=switch_frame,
				active_focus=focus,
				ledger=ledger,
				reason=switch_reason or "unique_prior_scope_match",
				confidence=focus.confidence if focus else 0.0,
				scope_age_turns=age,
				candidates=switch_candidates,
			)

		latest = ledger.newest_retrievable()
		age = _scope_age(current_turn, latest) if latest else None
		if latest and (age is None or age <= self.recent_follow_up_turn_window):
			focus = latest.to_active_focus(
				source="scope_ledger",
				confidence=max(self.min_continue_confidence, latest.confidence),
				last_confirmed_turn=age,
			)
			return ScopeDecision(
				decision="continued",
				frame=latest,
				active_focus=focus,
				ledger=ledger,
				reason="recent_referential_follow_up",
				confidence=focus.confidence if focus else 0.0,
				scope_age_turns=age,
			)

		return ScopeDecision(
			decision="none",
			ledger=ledger,
			reason="no_recent_unambiguous_scope",
			confidence=0.0,
			scope_age_turns=age,
		)

	def _ledger_from_inputs(
		self,
		*,
		session_meta: dict[str, Any] | None,
		recent_messages: list[BaseMessage],
		current_turn: int | None,
	) -> ScopeLedger:
		ledger = ScopeLedger.from_session_meta(session_meta, max_frames=self.max_frames)
		for idx, message in enumerate(recent_messages):
			meta = _message_meta(message)
			frame = scope_frame_from_turn_meta(meta)
			if not frame:
				continue
			turn_index = frame.last_used_turn or _message_turn_index(current_turn, len(recent_messages), idx)
			ledger.remember(frame, turn_index=turn_index)
		return ledger

	def _resolve_switch_back(self, query: str, ledger: ScopeLedger) -> tuple[ScopeFrame | None, list[dict[str, Any]], str]:
		text = query.lower()
		if self._has_ordinal_scope_reference(text):
			frame = ledger.oldest_retrievable()
			return frame, [frame.to_trace()] if frame else [], "ordinal_first_scope" if frame else "no_prior_scope"

		label_matches = self._label_matches(text, ledger)
		if len(label_matches) == 1:
			return label_matches[0], [label_matches[0].to_trace()], "unique_scope_label_match"
		if len(label_matches) > 1:
			return None, [frame.to_trace() for frame in label_matches], "ambiguous"

		if re.search(r"\b(go|switch|return|back)\s+(back\s+)?to\b", text):
			return None, [frame.to_trace() for frame in ledger.frames if frame.is_retrievable_scope()], "ambiguous"

		return None, [], ""

	def _label_matches(self, lower_query: str, ledger: ScopeLedger) -> list[ScopeFrame]:
		matches: list[ScopeFrame] = []
		for frame in ledger.frames:
			if not frame.is_retrievable_scope():
				continue
			markers = _normalized_strings([
				*frame.labels,
				*frame.entity_markers,
				frame.document_filename,
				*frame.document_filenames,
				frame.project_id,
				frame.document_id,
				*frame.document_ids,
			])
			if any(_is_switchback_marker(marker) and marker.lower() in lower_query for marker in markers):
				matches.append(frame)
		return matches

	@staticmethod
	def _is_referential_follow_up(query: str) -> bool:
		text = (query or "").strip().lower()
		if not text:
			return False
		words = set(re.findall(r"\b\w+\b", text))
		referential_words = {
			"this", "that", "these", "those", "it", "its", "them", "they",
			"above", "previous", "prior", "same", "earlier",
		}
		if words & referential_words:
			return True
		if ScopeContinuityResolver._has_ordinal_scope_reference(text):
			return True
		scope_noun = r"(agreement|contract|document|doc|file|pdf|project|matter|order|record|one)"
		if re.search(rf"\b(last|latest|recent|current)\s+{scope_noun}s?\b", text):
			return True
		return any(phrase in text for phrase in (
			"tell me more", "explain more", "continue", "go deeper", "summarize again",
			"what about the", "based on that", "based on this", "go back", "switch back",
			"return to", "back to",
		))

	@staticmethod
	def _has_ordinal_scope_reference(text: str) -> bool:
		scope_noun = r"(agreement|contract|document|doc|file|pdf|project|matter|order|record)"
		if re.search(rf"\b(first|original|initial)\s+{scope_noun}s?\b", text):
			return True
		return bool(re.search(rf"\b(go|switch|return|back)\b.*\b(first|original|initial)\b.*\b({scope_noun}|one)s?\b", text))


def scope_frame_from_request(request: Any, *, current_turn: int | None = None) -> ScopeFrame | None:
	filters = request_filters(request)
	if "document_ids" in filters and filters.get("document_ids") == []:
		return ScopeFrame(
			scope_type="explicit_empty",
			source=str((getattr(request, "metadata", None) or {}).get("document_scope_origin") or "request_filters"),
			confidence=1.0,
			first_seen_turn=current_turn,
			last_used_turn=current_turn,
		)
	document_ids = _normalized_strings([filters.get("document_id"), *_list_value(filters.get("document_ids"))])
	project_id = _text_or_none(filters.get("project_id"))
	if not document_ids and not project_id:
		return None
	filenames = trusted_document_filenames(request)
	scope_type: ScopeType
	if project_id:
		scope_type = "project"
	elif len(document_ids) > 1:
		scope_type = "multi_document"
	else:
		scope_type = "document"
	return ScopeFrame(
		scope_type=scope_type,
		document_id=document_ids[0] if len(document_ids) == 1 else None,
		document_ids=document_ids if len(document_ids) > 1 or project_id else [],
		project_id=project_id,
		document_filename=filenames[0] if len(filenames) == 1 else None,
		document_filenames=filenames,
		labels=_labels_from_request(request, filenames=filenames, project_id=project_id, document_ids=document_ids),
		entity_markers=_extract_entity_markers([str(getattr(request, "query", "") or ""), *filenames]),
		source=str((getattr(request, "metadata", None) or {}).get("document_scope_origin") or "request_filters"),
		confidence=0.98,
		first_seen_turn=current_turn,
		last_used_turn=current_turn,
	)


def scope_frame_from_active_focus(active_focus: dict[str, Any] | ActiveFocus | None) -> ScopeFrame | None:
	payload = active_focus.model_dump() if hasattr(active_focus, "model_dump") else active_focus
	if not isinstance(payload, dict):
		return None
	document_ids = _normalized_strings([payload.get("document_id"), *_list_value(payload.get("document_ids"))])
	project_id = _text_or_none(payload.get("project_id"))
	if not document_ids and not project_id:
		return None
	scope_type: ScopeType
	if project_id:
		scope_type = "project"
	elif len(document_ids) > 1:
		scope_type = "multi_document"
	else:
		scope_type = "document"
	filenames = _normalized_strings([payload.get("document_filename"), *_list_value(payload.get("document_filenames"))])
	return ScopeFrame(
		scope_type=scope_type,
		document_id=document_ids[0] if len(document_ids) == 1 else None,
		document_ids=document_ids if len(document_ids) > 1 or project_id else [],
		project_id=project_id,
		document_filename=filenames[0] if len(filenames) == 1 else None,
		document_filenames=filenames,
		labels=_normalized_strings([*_list_value(payload.get("labels")), *filenames, project_id, *document_ids]),
		entity_markers=_normalized_strings(_list_value(payload.get("entity_markers"))),
		source=str(payload.get("source") or "active_focus"),
		confidence=_bounded_confidence(payload.get("confidence"), 0.82),
		last_used_turn=_int_or_none(payload.get("last_used_turn")),
	)


def scope_frame_from_turn_meta(meta: dict[str, Any] | None) -> ScopeFrame | None:
	if not isinstance(meta, dict):
		return None
	if isinstance(meta.get("scope"), dict):
		frame = scope_frame_from_payload(meta.get("scope"))
		if frame:
			return frame
	document_ids = _normalized_strings([meta.get("document_id"), *_list_value(meta.get("document_ids"))])
	project_id = _text_or_none(meta.get("project_id"))
	if not document_ids and not project_id:
		return None
	filenames = _normalized_strings(meta.get("documents_referenced") or [])
	return ScopeFrame(
		scope_type="project" if project_id else ("multi_document" if len(document_ids) > 1 else "document"),
		document_id=document_ids[0] if len(document_ids) == 1 else None,
		document_ids=document_ids if len(document_ids) > 1 or project_id else [],
		project_id=project_id,
		document_filename=filenames[0] if len(filenames) == 1 else None,
		document_filenames=filenames,
		labels=_normalized_strings([*filenames, project_id, *document_ids]),
		entity_markers=_normalized_strings([*filenames, project_id, *document_ids]),
		source=str(meta.get("scope_source") or "history_meta"),
		confidence=0.87,
		last_used_turn=_int_or_none(meta.get("turn_index") or meta.get("last_used_turn")),
	)


def scope_frame_from_mcp_context(mcp_context: Any) -> ScopeFrame | None:
	request_frame = scope_frame_from_request(getattr(mcp_context, "request", None))
	if request_frame:
		return request_frame
	active_focus = (getattr(mcp_context, "memory", {}) or {}).get("active_focus")
	return scope_frame_from_active_focus(active_focus)


def scope_frame_from_payload(payload: Any) -> ScopeFrame | None:
	if not isinstance(payload, dict):
		return None
	try:
		frame = ScopeFrame.model_validate(payload)
	except Exception:
		return None
	return frame if frame.has_executable_scope() else None


def _message_meta(message: BaseMessage) -> dict[str, Any]:
	return dict(getattr(message, "additional_kwargs", {}) or {}).get("ce_meta") or {}


def _current_turn(session_meta: dict[str, Any] | None) -> int | None:
	value = _int_or_none((session_meta or {}).get("total_turns"))
	return value + 1 if value is not None else None


def _message_turn_index(current_turn: int | None, total_messages: int, index: int) -> int | None:
	if current_turn is None:
		return None
	messages_from_end = max(0, total_messages - index - 1)
	turns_from_end = max(1, (messages_from_end // 2) + 1)
	return max(1, current_turn - turns_from_end)


def _scope_age(current_turn: int | None, frame: ScopeFrame | None) -> int | None:
	if current_turn is None or not frame or frame.last_used_turn is None:
		return None
	return max(0, current_turn - frame.last_used_turn)


def _labels_from_request(request: Any, *, filenames: list[str], project_id: str | None, document_ids: list[str]) -> list[str]:
	return _normalized_strings([*filenames, project_id, *document_ids])


def _extract_entity_markers(texts: Iterable[str]) -> list[str]:
	markers: list[str] = []
	for text in texts:
		markers.extend(_FILENAME_PATTERN.findall(text or ""))
		for marker in _ENTITY_PATTERN.findall(text or ""):
			words = re.findall(r"\b[A-Za-z0-9&.\-]+\b", marker)
			if len(words) < 2:
				continue
			if words[0].lower() in _ENTITY_STOPWORDS:
				words = words[1:]
			if len(words) >= 2:
				markers.append(" ".join(words))
	return _normalized_strings(markers)[:8]


def _is_switchback_marker(marker: Any) -> bool:
	text = str(marker or "").strip().lower()
	return bool(len(text) >= 3 and text not in _ENTITY_STOPWORDS)


def _normalized_strings(values: Iterable[Any]) -> list[str]:
	normalized: list[str] = []
	seen: set[str] = set()
	for value in values:
		text = str(value or "").strip()
		if not text:
			continue
		key = text.lower()
		if key in seen:
			continue
		seen.add(key)
		normalized.append(text)
	return normalized


def _list_value(value: Any) -> list[Any]:
	if value is None:
		return []
	if isinstance(value, (list, tuple, set)):
		return list(value)
	return [value]


def _text_or_none(value: Any) -> str | None:
	text = str(value or "").strip()
	return text or None


def _int_or_none(value: Any) -> int | None:
	try:
		return int(value)
	except (TypeError, ValueError):
		return None


def _bounded_confidence(value: Any, default: float) -> float:
	try:
		return max(0.0, min(float(value), 1.0))
	except (TypeError, ValueError):
		return default
