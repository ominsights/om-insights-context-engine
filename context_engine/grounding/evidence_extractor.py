"""Evidence snapshot extraction for deterministic answer grounding."""

import json
from typing import Any, Dict, Iterable, List, Optional

from context_engine.grounding.protocols import GroundingEvidenceExtractorProtocol
from context_engine.grounding.models import GroundingEvidenceSnapshot


class GroundingEvidenceExtractor(GroundingEvidenceExtractorProtocol):
	"""Normalizes tool messages and cached tool-result dicts into reusable evidence facts."""

	def __init__(self, max_evidence_chars: int = 20000):
		self.max_evidence_chars=max(1, int(max_evidence_chars or 20000))

	def extract(
		self,
		tool_messages: Optional[Iterable[Any]] = None,
		tool_stage_summary: Optional[Dict[str, Any]] = None,
		request_filters: Optional[Dict[str, Any]] = None,
	) -> GroundingEvidenceSnapshot:
		stage=dict(tool_stage_summary or {})
		filters=dict(request_filters or {})
		selected_tools=self._unique(stage.get("selected_tools") or [])
		failed_tools=self._unique((stage.get("failed_tools") or []) + (stage.get("tools_failed") or []))
		empty_tools=self._unique(stage.get("tools_empty_result") or stage.get("empty_tools") or [])
		executed_tools=[]
		document_ids=[]
		project_ids=[]
		source_ids=[]
		evidence_parts=[]
		metadata={
			"request_filters": filters,
			"project_scoped_values": [],
			"document_scoped_values": [],
			"tool_status_by_name": {},
		}

		tool_result_count=0
		usable_evidence_count=0
		for raw in list(tool_messages or []):
			tool_result_count+=1
			item=self._normalize_item(raw)
			tool_name=item.get("tool_name")
			if tool_name:
				executed_tools.append(tool_name)
			payload=item.get("payload")
			item_metadata=item.get("metadata") or {}
			content=item.get("content", "")
			status=self._status_for(payload=payload, metadata=item_metadata, content=content)
			if tool_name:
				metadata["tool_status_by_name"][tool_name]=status
			if status["failed"] and tool_name:
				failed_tools.append(tool_name)
			if status["empty"] and tool_name:
				empty_tools.append(tool_name)

			self._collect_scope_metadata(payload, item_metadata, metadata, document_ids, project_ids, source_ids)
			texts=self._extract_texts(payload=payload, fallback_text=content)
			if texts and not status["failed"] and not status["empty"]:
				usable_evidence_count+=1
				evidence_parts.extend(texts)

		evidence_text=self._cap_text("\n\n".join(part for part in evidence_parts if part))
		metadata["project_scoped"]=self._collapse_scope_values(metadata["project_scoped_values"])
		metadata["document_scoped"]=self._collapse_scope_values(metadata["document_scoped_values"])
		metadata["document_ids"]=self._unique(document_ids)
		metadata["project_ids"]=self._unique(project_ids)
		metadata["source_ids"]=self._unique(source_ids)

		return GroundingEvidenceSnapshot(
			tool_result_count=tool_result_count,
			usable_evidence_count=usable_evidence_count,
			failed_tool_count=len(self._unique(failed_tools)),
			empty_tool_count=len(self._unique(empty_tools)),
			selected_tools=selected_tools,
			executed_tools=self._unique(executed_tools),
			failed_tools=self._unique(failed_tools),
			empty_tools=self._unique(empty_tools),
			document_ids=self._unique(document_ids),
			project_ids=self._unique(project_ids),
			source_ids=self._unique(source_ids),
			evidence_text=evidence_text,
			metadata=metadata,
		)

	def _normalize_item(self, raw: Any) -> Dict[str, Any]:
		if hasattr(raw, "content") and hasattr(raw, "tool_call_id"):
			content=getattr(raw, "content", "") or ""
			payload=self._maybe_json(content)
			return {
				"content": content,
				"payload": payload,
				"tool_name": getattr(raw, "name", "") or "",
				"metadata": self._message_metadata(raw),
			}
		if isinstance(raw, dict):
			content=raw.get("content", raw.get("data", ""))
			payload=self._maybe_json(content)
			if isinstance(payload, str) and any(key in raw for key in ("data", "metadata", "success", "error")):
				payload=dict(raw)
			return {
				"content": content if isinstance(content, str) else json.dumps(content, default=str),
				"payload": payload,
				"tool_name": raw.get("tool_name") or raw.get("name") or raw.get("tool") or "",
				"metadata": raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {},
			}
		content=str(raw)
		return {"content": content, "payload": self._maybe_json(content), "tool_name": "", "metadata": {}}

	@staticmethod
	def _message_metadata(message: Any) -> Dict[str, Any]:
		for attr in ("metadata", "response_metadata", "additional_kwargs"):
			value=getattr(message, attr, None)
			if isinstance(value, dict):
				return value
		return {}

	@staticmethod
	def _maybe_json(value: Any) -> Any:
		if isinstance(value, (dict, list)):
			return value
		if not isinstance(value, str):
			return str(value)
		text=value.strip()
		if not text:
			return ""
		if text[0] not in "{[":
			return text
		try:
			return json.loads(text)
		except (TypeError, json.JSONDecodeError):
			return value

	def _status_for(self, *, payload: Any, metadata: Dict[str, Any], content: str) -> Dict[str, bool]:
		failed=False
		empty=False
		if isinstance(payload, dict):
			failed=payload.get("success") is False or bool(payload.get("error"))
			if self._contains_empty_result_set(payload):
				empty=True
			data=payload.get("data")
			if payload.get("raw_chunks") == []:
				empty=True
			if isinstance(data, dict) and data.get("raw_chunks") == []:
				empty=True
			if data in ({}, [], None) and "data" in payload and not payload.get("raw_chunks"):
				empty=True
		failed=failed or metadata.get("success") is False or bool(metadata.get("error"))
		stripped=(content or "").strip()
		empty=empty or stripped in {"", "{}", "[]", "null", "None", "No results found"}
		return {"failed": bool(failed), "empty": bool(empty)}

	def _contains_empty_result_set(self, value: Any) -> bool:
		"""Detect search/result envelopes that explicitly report zero evidence."""
		if isinstance(value, dict):
			for key in ("raw_chunks", "chunks", "results"):
				if key in value and value.get(key) == []:
					return True
			for key in ("data", "payload", "result"):
				child=value.get(key)
				if isinstance(child, (dict, list)) and self._contains_empty_result_set(child):
					return True
		elif isinstance(value, list):
			for item in value:
				if self._contains_empty_result_set(item):
					return True
		return False

	def _extract_texts(self, *, payload: Any, fallback_text: str) -> List[str]:
		texts=[]
		if isinstance(payload, dict):
			self._collect_texts_from_value(payload, texts)
		elif isinstance(payload, list):
			self._collect_texts_from_value(payload, texts)
		if not texts and fallback_text:
			texts.append(str(fallback_text))
		return [self._cap_text(text) for text in texts if str(text).strip()]

	def _collect_texts_from_value(self, value: Any, texts: List[str]) -> None:
		if isinstance(value, dict):
			for key in ("content", "text", "chunk", "summary", "answer"):
				item=value.get(key)
				if isinstance(item, str) and item.strip():
					texts.append(item)
			for key in ("raw_chunks", "chunks", "results", "sources"):
				item=value.get(key)
				if isinstance(item, (list, dict)):
					self._collect_texts_from_value(item, texts)
			data=value.get("data")
			if isinstance(data, (list, dict)):
				self._collect_texts_from_value(data, texts)
		elif isinstance(value, list):
			for item in value:
				self._collect_texts_from_value(item, texts)

	def _collect_scope_metadata(
		self,
		payload: Any,
		item_metadata: Dict[str, Any],
		metadata: Dict[str, Any],
		document_ids: List[str],
		project_ids: List[str],
		source_ids: List[str],
	) -> None:
		for source in (item_metadata, payload):
			self._collect_scope_recursive(source, metadata, document_ids, project_ids, source_ids)

	def _collect_scope_recursive(
		self,
		source: Any,
		metadata: Dict[str, Any],
		document_ids: List[str],
		project_ids: List[str],
		source_ids: List[str],
	) -> None:
		if isinstance(source, dict):
			self._collect_scope_from_dict(source, metadata, document_ids, project_ids, source_ids)
			for value in source.values():
				if isinstance(value, (dict, list)):
					self._collect_scope_recursive(value, metadata, document_ids, project_ids, source_ids)
		elif isinstance(source, list):
			for item in source:
				self._collect_scope_recursive(item, metadata, document_ids, project_ids, source_ids)

	def _collect_scope_from_dict(
		self,
		source: Dict[str, Any],
		metadata: Dict[str, Any],
		document_ids: List[str],
		project_ids: List[str],
		source_ids: List[str],
	) -> None:
		if not isinstance(source, dict):
			return
		if "project_scoped" in source:
			metadata["project_scoped_values"].append(bool(source.get("project_scoped")))
		if "document_scoped" in source:
			metadata["document_scoped_values"].append(bool(source.get("document_scoped")))
		for key in ("document_id", "doc_id"):
			if source.get(key):
				document_ids.extend(self._as_list(source.get(key)))
		if source.get("document_ids"):
			document_ids.extend(self._as_list(source.get("document_ids")))
		if source.get("project_id"):
			project_ids.extend(self._as_list(source.get("project_id")))
		for key in ("source_id", "id"):
			if source.get(key):
				source_ids.extend(self._as_list(source.get(key)))

	@staticmethod
	def _collapse_scope_values(values: List[bool]) -> Optional[bool]:
		if not values:
			return None
		return all(bool(value) for value in values)

	@staticmethod
	def _as_list(value: Any) -> List[str]:
		if value is None:
			return []
		if isinstance(value, (list, tuple, set)):
			values=value
		else:
			values=[value]
		return [str(item).strip() for item in values if str(item).strip()]

	@staticmethod
	def _unique(values: Iterable[Any]) -> List[str]:
		seen=set()
		result=[]
		for value in values or []:
			text=str(value).strip()
			if text and text not in seen:
				seen.add(text)
				result.append(text)
		return result

	def _cap_text(self, text: str) -> str:
		text=str(text or "")
		return text[:self.max_evidence_chars]
