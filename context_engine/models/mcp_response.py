"""Typed response contracts for Context Engine query APIs."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple

from pydantic import BaseModel, ConfigDict, Field


class SourceRef(BaseModel):
	"""Generic source reference for answer provenance."""

	kind: Literal["document", "url", "record", "tool_result"]="tool_result"
	source_id: Optional[str]=None
	label: str=Field(..., min_length=1)
	tool: str=Field(..., min_length=1)
	locator: Optional[str]=None
	relevance: Optional[float]=Field(default=None, ge=0.0, le=1.0)

	model_config=ConfigDict(extra="forbid")


class CacheMetadata(BaseModel):
	"""Response-safe cache metadata."""

	hit: bool=False
	tier: Optional[str]=None
	check_time_ms: Optional[float]=None
	service_time_ms: Optional[float]=None

	model_config=ConfigDict(extra="forbid")


class TokenUsageSummary(BaseModel):
	"""Token accounting surfaced on the synchronous response."""

	pass1_input: int=0
	pass1_output: int=0
	pass2_input: int=0
	pass2_output: int=0
	total: int=0

	model_config=ConfigDict(extra="forbid")

	@classmethod
	def from_usage(cls, *, combined_usage: Optional[Dict[str, Any]],
				  pass2_usage: Optional[Dict[str, Any]] = None) -> "TokenUsageSummary":
		combined=_normalized_token_usage(combined_usage)
		pass2=_normalized_token_usage(pass2_usage)
		pass1_input=max(0, combined["input"] - pass2["input"])
		pass1_output=max(0, combined["output"] - pass2["output"])
		return cls(
			pass1_input=pass1_input,
			pass1_output=pass1_output,
			pass2_input=pass2["input"],
			pass2_output=pass2["output"],
			total=combined["total"],
		)


class CEResponseData(BaseModel):
	"""Public response contract returned by the main CE query endpoint."""

	schema_version: str="ce_response.v1"
	request_id: Optional[str]=None
	trace_id: Optional[str]=None
	response: str
	response_mode: str="auto"
	structured_data: Optional[Dict[str, Any]]=None
	result_kind: Literal["single_turn"]="single_turn"
	tools_used: List[str]=Field(default_factory=list)
	sources: List[SourceRef]=Field(default_factory=list)
	token_usage: TokenUsageSummary=Field(default_factory=TokenUsageSummary)
	context_strategy: Dict[str, Any]=Field(default_factory=dict)
	execution_warnings: List[Dict[str, Any]]=Field(default_factory=list)
	cache: CacheMetadata=Field(default_factory=CacheMetadata)
	debug_logs: List[str]=Field(default_factory=list)

	model_config=ConfigDict(extra="forbid")


@dataclass
class InternalResponseBundle:
	"""Internal transport bundle that keeps cache/provenance off the public payload."""

	public: CEResponseData
	tool_messages: List[Any]=field(default_factory=list)
	grounding_guard_result: Optional[Dict[str, Any]]=None


class ContextEngineQueryResponse(BaseModel):
	"""Typed outer response for the main query endpoint."""

	success: bool
	data: CEResponseData
	error: Optional[str]=None

	model_config=ConfigDict(extra="forbid")


class MCPResponse(BaseModel):
	"""Generic response model for non-query CE endpoints."""

	success: bool=Field(..., description="Boolean flag indicating whether the request was processed successfully")
	data: Optional[Dict[str, Any]]=Field(default_factory=dict,
										 description="Dictionary containing the endpoint-specific response payload")
	error: Optional[str]=Field(None,
							   description="Optional error message describing what went wrong if success is False")

	model_config=ConfigDict(extra="forbid")


def build_structured_data(response_text: str, response_mode: Optional[str]) -> Optional[Dict[str, Any]]:
	"""Best-effort parse for modes that request machine-readable output."""
	if str(response_mode or "").strip().lower() not in {"raw_json", "structured"}:
		return None
	try:
		parsed=json.loads(response_text)
	except (TypeError, json.JSONDecodeError):
		return None
	return parsed if isinstance(parsed, dict) else {"value": parsed}


def extract_tools_used(tool_results: Sequence[Any], preferred_tools: Optional[Iterable[str]] = None) -> List[str]:
	"""Return stable tool slugs/names used to generate evidence."""
	names: List[str]=[]
	if preferred_tools:
		names.extend(_normalized_names(preferred_tools))
	for item in tool_results or []:
		payload=_extract_payload(item)
		if _is_precondition_blocked_tool_result(payload):
			continue
		tool_name=_extract_tool_name(item)
		if tool_name:
			names.append(tool_name)
	return list(dict.fromkeys(_normalized_names(names)))


def extract_source_refs(tool_results: Sequence[Any]) -> List[SourceRef]:
	"""Build generic source references from tool results without exposing raw chunks."""
	refs: List[SourceRef]=[]
	seen: set[Tuple[str, Optional[str], str, str, Optional[str]]]=set()
	for item in tool_results or []:
		tool_name=_extract_tool_name(item) or "unknown"
		payload=_extract_payload(item)
		for ref in _extract_source_refs_from_payload(payload, tool_name):
			key=(ref.kind, ref.source_id, ref.label, ref.tool, ref.locator)
			if key in seen:
				continue
			seen.add(key)
			refs.append(ref)
	return refs[:24]


def _normalized_token_usage(token_usage: Optional[Dict[str, Any]]) -> Dict[str, int]:
	data=token_usage or {}
	return {
		"input": int(data.get("input", 0) or 0),
		"output": int(data.get("output", 0) or 0),
		"total": int(data.get("total", 0) or 0),
	}


def _normalized_names(values: Iterable[str]) -> List[str]:
	return [name.strip() for name in values if isinstance(name, str) and name.strip()]


def _extract_tool_name(item: Any) -> Optional[str]:
	if isinstance(item, dict):
		for key in ("tool_name", "name", "tool"):
			value=item.get(key)
			if isinstance(value, str) and value.strip():
				return value.strip()
	if hasattr(item, "name") and isinstance(getattr(item, "name", None), str):
		value=getattr(item, "name", "").strip()
		if value:
			return value
	content_payload=_extract_payload(item)
	if isinstance(content_payload, dict):
		for key in ("tool_name", "name", "tool"):
			value=content_payload.get(key)
			if isinstance(value, str) and value.strip():
				return value.strip()
	return None


def _extract_payload(item: Any) -> Any:
	if isinstance(item, dict):
		if "content" in item:
			return _parse_json_or_keep(item.get("content"))
		return item
	content=getattr(item, "content", None)
	return _parse_json_or_keep(content)


def _parse_json_or_keep(value: Any) -> Any:
	if isinstance(value, str):
		try:
			return json.loads(value)
		except (TypeError, json.JSONDecodeError):
			return value
	return value


_PRECONDITION_BLOCKED_ERROR_CODES={
	"EVIDENCE_SCOPE_REQUIRED",
	"TOOL_REQUIRED_ARTIFACT_MISSING",
	"SCOPE_REQUIRED",
	"CLARIFICATION_REQUIRED",
	"EVIDENCE_UNAVAILABLE",
	"PROVIDER_UNAVAILABLE",
	"PLANNER_INVALID",
	"POLICY_BLOCKED",
	"BUDGET_EXCEEDED",
}


def _is_precondition_blocked_tool_result(payload: Any) -> bool:
	"""Return true for tool-result envelopes that were blocked before execution."""
	if not isinstance(payload, dict):
		return False
	error_code=_first_str(payload, "error_code", "code")
	error_payload=payload.get("error")
	if not error_code and isinstance(error_payload, dict):
		error_code=_first_str(error_payload, "error_code", "code")
	status=str(payload.get("status") or "").strip().upper()
	if payload.get("success") is not False and status not in {"ERROR", "BLOCKED"}:
		return False
	if error_code and error_code.upper() in _PRECONDITION_BLOCKED_ERROR_CODES:
		return True
	return status in _PRECONDITION_BLOCKED_ERROR_CODES


def _extract_source_refs_from_payload(payload: Any, tool_name: str) -> List[SourceRef]:
	if payload is None:
		return []
	if isinstance(payload, dict):
		refs: List[SourceRef]=[]
		# ToolResultEnvelope form: prefer underlying data for richer refs, but keep citations too.
		if "data" in payload:
			refs.extend(_extract_source_refs_from_payload(payload.get("data"), tool_name))
		if "sources" in payload:
			refs.extend(_extract_source_refs_from_sources(payload.get("sources"), tool_name))
		if "citations" in payload:
			refs.extend(_extract_source_refs_from_sources(payload.get("citations"), tool_name))
		if "source_refs" in payload:
			refs.extend(_extract_source_refs_from_sources(payload.get("source_refs"), tool_name))
		if "structured_data" in payload:
			refs.extend(_extract_source_refs_from_payload(payload.get("structured_data"), tool_name))
		if "raw_chunks" in payload:
			refs.extend(_extract_source_refs_from_raw_chunks(payload.get("raw_chunks"), tool_name))
		if "results" in payload:
			refs.extend(_extract_source_refs_from_raw_chunks(payload.get("results"), tool_name))
		return refs
	if isinstance(payload, list):
		refs: List[SourceRef]=[]
		for entry in payload:
			refs.extend(_extract_source_refs_from_payload(entry, tool_name))
		return refs
	if isinstance(payload, str):
		return []
	return []


def _extract_source_refs_from_sources(sources: Any, tool_name: str) -> List[SourceRef]:
	if not isinstance(sources, list):
		return []
	refs: List[SourceRef]=[]
	for item in sources[:24]:
		if isinstance(item, dict):
			source_id=_first_str(item, "source_id", "document_id", "id", "url", "citation", "case_name")
			label=_first_str(
				item,
				"label",
				"filename",
				"title",
				"source",
				"url",
				"document_id",
				"case_name",
				"citation",
				"source_ref",
			) or "Source"
			locator=_build_locator(item)
			refs.append(SourceRef(
				kind=_guess_source_kind(item),
				source_id=source_id,
				label=label,
				tool=tool_name,
				locator=locator,
				relevance=_normalize_relevance(item.get("relevance") or item.get("score") or item.get("citation_score")),
			))
		elif isinstance(item, str) and item.strip():
			refs.append(SourceRef(kind=_guess_kind_from_label(item), label=item.strip(), tool=tool_name))
	return refs


def _extract_source_refs_from_raw_chunks(raw_chunks: Any, tool_name: str) -> List[SourceRef]:
	if not isinstance(raw_chunks, list):
		return []
	refs: List[SourceRef]=[]
	for chunk in raw_chunks[:24]:
		if not isinstance(chunk, dict):
			continue
		source_id=_first_str(chunk, "document_id", "id", "url", "source")
		label=(
			_first_str(chunk, "filename", "document_title", "source", "url", "document_id")
			or "Source"
		)
		refs.append(SourceRef(
			kind=_guess_source_kind(chunk),
			source_id=source_id,
			label=label,
			tool=tool_name,
			locator=_build_locator(chunk),
			relevance=_normalize_relevance(
				chunk.get("relevance") or chunk.get("score") or chunk.get("citation_score")
			),
		))
	return refs


def _first_str(payload: Dict[str, Any], *keys: str) -> Optional[str]:
	for key in keys:
		value=payload.get(key)
		if isinstance(value, str) and value.strip():
			return value.strip()
	return None


def _normalize_relevance(value: Any) -> Optional[float]:
	if value is None:
		return None
	try:
		score=float(value)
	except (TypeError, ValueError):
		return None
	if score > 1.0:
		if score <= 100.0:
			score=score / 100.0
		else:
			return None
	return max(0.0, min(score, 1.0))


def _build_locator(payload: Dict[str, Any]) -> Optional[str]:
	page=payload.get("page") or payload.get("page_number")
	url=payload.get("url")
	record_key=payload.get("record_key") or payload.get("record_locator")
	if isinstance(page, int):
		return f"page:{page}"
	if isinstance(page, str) and page.strip():
		return f"page:{page.strip()}"
	if isinstance(url, str) and url.strip():
		return url.strip()
	if isinstance(record_key, str) and record_key.strip():
		return record_key.strip()
	return None


def _guess_source_kind(payload: Dict[str, Any]) -> Literal["document", "url", "record", "tool_result"]:
	if any(payload.get(key) for key in ("filename", "document_id", "document_title", "page", "page_number")):
		return "document"
	if isinstance(payload.get("url"), str) and payload.get("url", "").strip():
		return "url"
	if any(payload.get(key) for key in ("record_key", "record_locator")):
		return "record"
	return "tool_result"


def _guess_kind_from_label(label: str) -> Literal["document", "url", "record", "tool_result"]:
	if label.startswith("http://") or label.startswith("https://"):
		return "url"
	if " p." in label or "page" in label.lower():
		return "document"
	return "tool_result"
