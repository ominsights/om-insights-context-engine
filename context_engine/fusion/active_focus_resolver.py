"""Resolve the current working-memory focus from already-loaded request context."""

import re
from typing import Iterable, List, Optional

from langchain_core.messages import BaseMessage

from context_engine.core.interfaces import ActiveFocusResolverProtocol
from context_engine.models.context_strategy import ActiveFocus
from context_engine.scope_contract import trusted_document_filenames

_FILENAME_PATTERN=re.compile(r"\b[\w.\-]+\.(?:pdf|docx|doc|txt|csv|xlsx|xls|pptx|md)\b", flags=re.I)
_ENTITY_PATTERN=re.compile(r"\b[A-Z][A-Za-z0-9&.\-]+(?:\s+[A-Z][A-Za-z0-9&.\-]+){0,3}\b")


class ActiveFocusResolver(ActiveFocusResolverProtocol):
	"""Derive a focused document anchor without doing another retrieval pass."""

	def resolve(self, *, request, conversation_summary: str = "",
				recent_messages: Optional[List[BaseMessage]] = None) -> Optional[ActiveFocus]:
		recent_messages=recent_messages or []
		query=(getattr(request, "query", "") or "").strip()
		filters=getattr(request, "filters", None) or {}
		request_filenames=self._normalize_filenames(trusted_document_filenames(request))

		explicit_query_filenames=self._extract_filenames(query, candidates=request_filenames)
		if explicit_query_filenames:
			return self._build_focus(
				filenames=explicit_query_filenames,
				document_id=self._first_document_id(filters),
				source="query_filename",
				confidence=0.99,
				last_confirmed_turn=0,
				entity_texts=[query],
			)

		explicit_document_id=self._first_document_id(filters)
		if explicit_document_id:
			filename=request_filenames[0] if len(request_filenames)==1 else None
			return self._build_focus(
				filenames=[filename] if filename else [],
				document_id=explicit_document_id,
				source="request_filters",
				confidence=0.98 if filename else 0.92,
				last_confirmed_turn=0,
				entity_texts=[query],
			)

		if len(request_filenames)==1:
			return self._build_focus(
				filenames=request_filenames,
				document_id=None,
				source="request_document_filenames",
				confidence=0.90,
				last_confirmed_turn=0,
				entity_texts=[query],
			)

		if not self._is_referential_follow_up(query):
			return None

		for idx, message in enumerate(reversed(recent_messages)):
			meta=self._message_meta(message)
			meta_document_id=self._first_document_id(meta)
			meta_filenames=self._normalize_filenames(meta.get("documents_referenced"))
			if meta_document_id or meta_filenames:
				return self._build_focus(
					filenames=meta_filenames,
					document_id=meta_document_id,
					source="history_meta",
					confidence=0.87 if meta_filenames else 0.80,
					last_confirmed_turn=self._turn_offset(idx),
					entity_texts=[str(getattr(message, "content", "") or "")],
				)

			content_filenames=self._extract_filenames(str(getattr(message, "content", "") or ""),
													 candidates=request_filenames)
			if content_filenames:
				return self._build_focus(
					filenames=content_filenames,
					document_id=None,
					source="history_content",
					confidence=0.78,
					last_confirmed_turn=self._turn_offset(idx),
					entity_texts=[str(getattr(message, "content", "") or "")],
				)

		summary_filenames=self._extract_filenames(conversation_summary, candidates=request_filenames)
		if summary_filenames:
			return self._build_focus(
				filenames=summary_filenames,
				document_id=None,
				source="summary",
				confidence=0.68,
				last_confirmed_turn=None,
				entity_texts=[conversation_summary],
			)

		return None

	@staticmethod
	def _is_referential_follow_up(query: str) -> bool:
		text=(query or "").strip().lower()
		if not text:
			return False
		words=set(re.findall(r"\b\w+\b", text))
		referential_words={
			"this", "that", "these", "those", "it", "its", "them", "they",
			"above", "previous", "prior", "last", "same", "earlier",
		}
		if words & referential_words:
			return True
		return any(phrase in text for phrase in (
			"tell me more", "explain more", "continue", "go deeper", "summarize again",
			"what about the", "based on that", "based on this",
		))

	@staticmethod
	def _message_meta(message: BaseMessage) -> dict:
		return dict(getattr(message, "additional_kwargs", {}) or {}).get("ce_meta") or {}

	@staticmethod
	def _normalize_filenames(values: Optional[Iterable[str]]) -> List[str]:
		if not values:
			return []
		normalized=[]
		seen=set()
		for value in values:
			text=str(value or "").strip()
			if not text:
				continue
			lower=text.lower()
			if lower in seen:
				continue
			seen.add(lower)
			normalized.append(text)
		return normalized

	@staticmethod
	def _first_document_id(source: dict) -> Optional[str]:
		for key in ("document_id", "document_ids"):
			value=source.get(key)
			if isinstance(value, list):
				value=value[0] if value else None
			text=str(value or "").strip()
			if text:
				return text
		return None

	@classmethod
	def _extract_filenames(cls, text: str, *, candidates: Optional[List[str]] = None) -> List[str]:
		if not text:
			return []
		candidate_map={name.lower(): name for name in (candidates or [])}
		matches=[]
		seen=set()
		if candidate_map:
			lower_text=text.lower()
			for lower_name, canonical in candidate_map.items():
				if lower_name in lower_text and lower_name not in seen:
					seen.add(lower_name)
					matches.append(canonical)
			if matches:
				return matches
		for raw in _FILENAME_PATTERN.findall(text):
			filename=raw.strip().strip(".,:;)")
			if not filename:
				continue
			canonical=candidate_map.get(filename.lower(), filename)
			if canonical.lower() not in seen:
				seen.add(canonical.lower())
				matches.append(canonical)
		return matches

	@staticmethod
	def _turn_offset(message_index_from_end: int) -> int:
		return max(1, (message_index_from_end // 2) + 1)

	@classmethod
	def _build_focus(cls, *, filenames: List[str], document_id: Optional[str], source: str,
					 confidence: float, last_confirmed_turn: Optional[int],
					 entity_texts: Optional[List[str]] = None) -> ActiveFocus:
		filenames=cls._normalize_filenames(filenames)
		focus_type="multi_document" if len(filenames) > 1 else "document"
		entity_markers=cls._extract_entity_markers(filenames=filenames, document_id=document_id,
												  texts=entity_texts or [])
		return ActiveFocus(
			focus_type=focus_type,
			document_id=document_id,
			document_filename=filenames[0] if len(filenames)==1 else None,
			document_filenames=filenames,
			entity_markers=entity_markers,
			source=source,
			confidence=confidence,
			last_confirmed_turn=last_confirmed_turn,
		)

	@classmethod
	def _extract_entity_markers(cls, *, filenames: List[str], document_id: Optional[str],
								texts: List[str]) -> List[str]:
		markers=[]
		seen=set()

		def add(value: str) -> None:
			text=str(value or "").strip()
			if not text:
				return
			lower=text.lower()
			if lower in seen:
				return
			seen.add(lower)
			markers.append(text)

		for filename in filenames[:3]:
			add(filename)
		if document_id:
			add(document_id)
		for text in texts[:3]:
			for match in _ENTITY_PATTERN.findall(text or ""):
				add(match)
		return markers[:8]
