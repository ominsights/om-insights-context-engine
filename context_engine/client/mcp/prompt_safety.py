"""Prompt-facing sanitizers for MCP tool evidence.

Tool execution can keep retrieval metadata for observability, cache, and audit.
Provider prompts should see only user-meaningful evidence: source labels, page
locators when available, and excerpts.
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any, Dict, List, Optional

from langchain_core.messages import BaseMessage, ToolMessage

_RETRIEVAL_LABELS={"vector", "text", "lexical", "overview", "semantic", "hybrid"}
_INTERNAL_PATTERNS=(
	"chunk_id",
	"chunk_index",
	"raw_chunks",
	"similarity",
	"similarity_score",
	"metadata",
	"embedding",
	"source_id",
	"document_id",
)


def prompt_safe_tool_result_text(raw: Any) -> str:
	"""Return a provider-safe string for a tool result object or cached dict."""
	item=_normalize_raw_result(raw)
	payload=item.get("payload")
	if isinstance(payload, dict):
		safe_payload=sanitize_tool_result_payload(payload, tool_name=item.get("tool_name") or "")
		return json.dumps(safe_payload, ensure_ascii=False)
	content=str(item.get("content", "") or "")
	return _strip_internal_text_markers(content)


def prompt_safe_tool_message(message: BaseMessage) -> BaseMessage:
	"""Return a copy of a ToolMessage with prompt-safe content."""
	if not isinstance(message, ToolMessage):
		return message
	return ToolMessage(
		content=prompt_safe_tool_result_text(message),
		tool_call_id=getattr(message, "tool_call_id", ""),
		name=getattr(message, "name", None),
	)


def sanitize_artifact_payload_for_prompt(artifact_type: str, payload: Any) -> Any:
	"""Sanitize CE-injected artifact payloads before downstream tool LLM prompts."""
	if artifact_type != "evidence_chunks":
		return payload
	return _extract_evidence_items(payload) or []


def sanitize_tool_result_payload(payload: Dict[str, Any], *, tool_name: str = "") -> Dict[str, Any]:
	"""Build a prompt-safe tool result payload without retrieval internals."""
	summary=_safe_summary(str(payload.get("summary") or ""))
	data=payload.get("data") if "data" in payload else payload
	evidence=_extract_evidence_items(data)
	citations=_extract_citations(data)
	if not citations:
		citations=_extract_citations(payload)
	if not summary:
		if evidence:
			summary=f"Found {len(evidence)} relevant source excerpt{'s' if len(evidence) != 1 else ''}."
		else:
			summary=_safe_summary(str(payload.get("response") or payload.get("text") or ""))

	safe={
		"tool_name": str(payload.get("tool_name") or tool_name or "tool"),
		"status": str(payload.get("status") or ("error" if payload.get("success") is False else "success")),
		"summary": summary,
		"evidence": evidence[:20],
		"citations": citations[:20],
	}
	if bool(payload.get("truncated")):
		safe["truncated"]=True
	return safe


def _normalize_raw_result(raw: Any) -> Dict[str, Any]:
	if hasattr(raw, "content") and hasattr(raw, "tool_call_id"):
		content=getattr(raw, "content", "") or ""
		return {
			"content": content,
			"payload": _maybe_json(content),
			"tool_name": getattr(raw, "name", "") or "",
		}
	if isinstance(raw, dict):
		content=raw.get("content", raw.get("data", ""))
		payload=_maybe_json(content)
		if isinstance(payload, str) and any(key in raw for key in ("data", "success", "error", "sources")):
			payload=dict(raw)
		return {
			"content": content if isinstance(content, str) else json.dumps(content, default=str),
			"payload": payload,
			"tool_name": raw.get("tool_name") or raw.get("name") or raw.get("tool") or "",
		}
	content=str(raw)
	return {"content": content, "payload": _maybe_json(content), "tool_name": ""}


def _maybe_json(value: Any) -> Any:
	if isinstance(value, (dict, list)):
		return value
	if not isinstance(value, str):
		return str(value)
	text=value.strip()
	if not text or text[0] not in "{[":
		return value
	try:
		return json.loads(text)
	except (TypeError, json.JSONDecodeError):
		try:
			parsed=ast.literal_eval(text)
		except (SyntaxError, ValueError, TypeError):
			return value
		return parsed if isinstance(parsed, (dict, list)) else value


def _extract_evidence_items(value: Any) -> List[Dict[str, Any]]:
	raw_items=_find_evidence_records(value)
	evidence=[]
	for idx, item in enumerate(raw_items, start=1):
		text=_first_str(item, "excerpt", "content", "text", "summary", "answer")
		if not text:
			continue
		entry={
			"source": _source_label(item, idx),
			"excerpt": text.strip(),
		}
		page=_page_value(item)
		if page:
			entry["page"]=page
		evidence.append(entry)
	return evidence


def _find_evidence_records(value: Any) -> List[Dict[str, Any]]:
	if isinstance(value, list):
		records=[]
		for item in value:
			records.extend(_find_evidence_records(item))
		return records
	if not isinstance(value, dict):
		return []

	records=[]
	if any(isinstance(value.get(key), str) and value.get(key).strip() for key in ("content", "text", "excerpt")):
		records.append(value)
	for key in ("evidence", "results", "raw_chunks", "chunks", "items", "sources"):
		item=value.get(key)
		if isinstance(item, (dict, list)):
			records.extend(_find_evidence_records(item))
	data=value.get("data")
	if isinstance(data, (dict, list)):
		records.extend(_find_evidence_records(data))
	return records


def _extract_citations(value: Any) -> List[Dict[str, Any]]:
	records=_find_citation_records(value)
	citations=[]
	seen=set()
	for idx, item in enumerate(records, start=1):
		label=_source_label(item, idx)
		page=_page_value(item)
		key=(label, page)
		if key in seen:
			continue
		seen.add(key)
		citation={"source": label}
		if page:
			citation["page"]=page
		citations.append(citation)
	return citations


def _find_citation_records(value: Any) -> List[Dict[str, Any]]:
	if isinstance(value, list):
		records=[]
		for item in value:
			records.extend(_find_citation_records(item))
		return records
	if not isinstance(value, dict):
		return []
	records=[]
	if any(value.get(key) for key in ("filename", "document_filename", "document_title", "title", "page", "page_number")):
		records.append(value)
	for key in ("citations", "sources", "results", "raw_chunks", "chunks", "items", "data"):
		item=value.get(key)
		if isinstance(item, (dict, list)):
			records.extend(_find_citation_records(item))
	return records


def _source_label(item: Dict[str, Any], index: int) -> str:
	source=_first_str(item, "filename", "document_filename", "document_title", "title", "label")
	if not source:
		candidate=_first_str(item, "source")
		source="" if candidate.lower() in _RETRIEVAL_LABELS else candidate
	return source or f"Source {index}"


def _page_value(item: Dict[str, Any]) -> Optional[str]:
	page=item.get("page") or item.get("page_number")
	if page in (None, ""):
		return None
	return str(page).strip() or None


def _first_str(item: Dict[str, Any], *keys: str) -> str:
	for key in keys:
		value=item.get(key)
		if isinstance(value, str) and value.strip():
			return value.strip()
	return ""


def _safe_summary(text: str) -> str:
	text=_strip_internal_text_markers(text)
	return (
		text.replace("document chunks", "document excerpts")
		.replace("document chunk", "document excerpt")
		.replace("chunks", "excerpts")
		.replace("chunk", "excerpt")
	).strip()


def _strip_internal_text_markers(text: str) -> str:
	cleaned=str(text or "")
	for marker in _INTERNAL_PATTERNS:
		cleaned=re.sub(
			rf"['\"]?{re.escape(marker)}['\"]?\s*[:=]\s*['\"][^'\"]*['\"]\s*,?",
			"",
			cleaned,
			flags=re.IGNORECASE,
		)
		cleaned=re.sub(
			rf"['\"]?{re.escape(marker)}['\"]?\s*[:=]\s*[^,}}\]]+\s*,?",
			"",
			cleaned,
			flags=re.IGNORECASE,
		)
		cleaned=re.sub(rf"\b{re.escape(marker)}\b", "", cleaned, flags=re.IGNORECASE)
	return re.sub(r"[ \t]{2,}", " ", cleaned).strip()
