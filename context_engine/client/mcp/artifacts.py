"""Typed in-request artifacts for MCP tool orchestration.

The Context Engine does not understand tool semantics. It only enforces the
contracts tools declare: produced artifact types, accepted context budgets, and
ranking preferences. Large persisted artifact refs belong to the future
Workflow Engine; this board is intentionally request-local.
"""

from __future__ import annotations

import copy
import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional

from context_engine.client.mcp.tool_result_prompt_safety import sanitize_artifact_payload_for_prompt
from shared_layer.utils import estimate_payload_tokens

_INTRINSIC_CONTEXT_ARTIFACTS = {"request_context"}


def get_path(data: Any, path: Optional[str]) -> Any:
	"""Read a dotted path from a nested dict/list payload."""
	if not path:
		return data
	current=data
	for part in path.split("."):
		if isinstance(current, dict):
			current=current.get(part)
		elif isinstance(current, list):
			try:
				current=current[int(part)]
			except (ValueError, IndexError):
				return None
		else:
			return None
	return current


@dataclass(frozen=True)
class ArtifactAdmission:
	artifact_type: str
	producer_tool: str
	consumer_tool: str
	target_arg: str
	original_tokens: int
	admitted_tokens: int
	original_items: Optional[int]=None
	admitted_items: Optional[int]=None
	truncated: bool=False
	prefer: str="as_declared"

	def to_trace(self) -> Dict[str, Any]:
		return {
			"artifact_type": self.artifact_type,
			"producer_tool": self.producer_tool,
			"consumer_tool": self.consumer_tool,
			"target_arg": self.target_arg,
			"original_tokens": self.original_tokens,
			"admitted_tokens": self.admitted_tokens,
			"original_items": self.original_items,
			"admitted_items": self.admitted_items,
			"truncated": self.truncated,
			"prefer": self.prefer,
		}


@dataclass
class ToolArtifact:
	artifact_type: str
	producer_tool: str
	payload: Any
	schema_version: str
	rank_by: Optional[str]=None
	artifact_id: str=field(default_factory=lambda: f"art_{uuid.uuid4().hex[:12]}")
	token_estimate: int=0
	confidence: Optional[float]=None
	secret: bool=False
	promptable: bool=True
	cacheable: bool=False
	metadata: Dict[str, Any]=field(default_factory=dict)

	def __post_init__(self) -> None:
		if not self.token_estimate:
			self.token_estimate=estimate_payload_tokens(self.payload, json_serialize=True)

	def item_count(self) -> Optional[int]:
		if isinstance(self.payload, list):
			return len(self.payload)
		if isinstance(self.payload, dict):
			for key in ("chunks", "results", "items"):
				value=self.payload.get(key)
				if isinstance(value, list):
					return len(value)
		return None

	def admit_for(self, *, consumer_tool: str, artifact_type: str,
				  contract: Dict[str, Any]) -> tuple["ToolArtifact", ArtifactAdmission]:
		"""Return a compacted copy that satisfies a consumer input contract."""
		max_tokens=_positive_int(contract.get("max_tokens"))
		max_items=_positive_int(contract.get("max_items"))
		prefer=str(contract.get("prefer") or "as_declared")
		target_arg=str(contract.get("target_arg") or contract.get("field") or artifact_type)
		original_tokens=self.token_estimate
		original_items=self.item_count()
		payload=copy.deepcopy(self.payload)
		truncated=False

		if max_items:
			payload, item_truncated=_limit_items(payload, max_items, self.rank_by, prefer)
			truncated=truncated or item_truncated

		payload=sanitize_artifact_payload_for_prompt(self.artifact_type, payload)

		if max_tokens and estimate_payload_tokens(payload, json_serialize=True) > max_tokens:
			payload, token_truncated=_limit_tokens(payload, max_tokens, self.rank_by, prefer)
			truncated=truncated or token_truncated

		admitted=ToolArtifact(
			artifact_type=self.artifact_type,
			producer_tool=self.producer_tool,
			payload=payload,
			schema_version=self.schema_version,
			rank_by=self.rank_by,
			artifact_id=self.artifact_id,
			confidence=self.confidence,
			secret=self.secret,
			promptable=self.promptable,
			cacheable=self.cacheable,
			metadata=copy.deepcopy(self.metadata),
		)
		admission=ArtifactAdmission(
			artifact_type=artifact_type,
			producer_tool=self.producer_tool,
			consumer_tool=consumer_tool,
			target_arg=target_arg,
			original_tokens=original_tokens,
			admitted_tokens=admitted.token_estimate,
			original_items=original_items,
			admitted_items=admitted.item_count(),
			truncated=truncated or admitted.token_estimate < original_tokens,
			prefer=prefer,
		)
		return admitted, admission


class ArtifactBoard:
	"""Request-local registry of artifacts produced by MCP tool calls."""

	def __init__(self) -> None:
		self._by_type: Dict[str, List[ToolArtifact]]={}

	def add(self, artifact: ToolArtifact) -> None:
		if artifact.secret or not artifact.promptable:
			return
		self._by_type.setdefault(artifact.artifact_type, []).append(artifact)

	def has(self, artifact_type: str) -> bool:
		return bool(self._by_type.get(artifact_type))

	def best(self, artifact_type: str) -> Optional[ToolArtifact]:
		candidates=self._by_type.get(artifact_type) or []
		if not candidates:
			return None
		return max(candidates, key=lambda artifact: artifact.confidence or 0.0)

	def types(self) -> List[str]:
		return sorted(self._by_type)

	def count(self) -> int:
		return sum(len(items) for items in self._by_type.values())

	def to_trace(self) -> List[Dict[str, Any]]:
		trace=[]
		for artifact_type, artifacts in sorted(self._by_type.items()):
			for artifact in artifacts:
				trace.append({
					"artifact_id": artifact.artifact_id,
					"artifact_type": artifact_type,
					"producer_tool": artifact.producer_tool,
					"schema_version": artifact.schema_version,
					"rank_by": artifact.rank_by,
					"token_estimate": artifact.token_estimate,
					"item_count": artifact.item_count(),
				})
		return trace


def build_artifacts_from_result(*, tool_name: str, tool_metadata: Dict[str, Any],
								result_content: Any) -> List[ToolArtifact]:
	"""Extract declared artifacts from a tool result without semantic branching."""
	provides=_as_list(tool_metadata.get("provides"))
	if not provides:
		return []
	parsed=_parse_result_content(result_content)
	if parsed is None:
		return []
	if isinstance(parsed, dict) and parsed.get("success") is False:
		return []

	output_artifacts=tool_metadata.get("output_artifacts") or {}
	artifacts=[]
	for artifact_type in provides:
		spec=output_artifacts.get(artifact_type) or {}
		source_path=spec.get("source_path")
		payload=get_path(parsed, source_path) if source_path else _default_payload(parsed)
		if payload in (None, "", [], {}):
			continue
		artifacts.append(ToolArtifact(
			artifact_type=artifact_type,
			producer_tool=tool_name,
			payload=payload,
			schema_version=str(spec.get("schema_version") or f"{artifact_type}.v1"),
			rank_by=spec.get("rank_by"),
			confidence=_optional_float(spec.get("confidence")),
			secret=bool(spec.get("secret", False)),
			promptable=bool(spec.get("promptable", True)),
			cacheable=bool(spec.get("cacheable", False)),
			metadata={k: v for k, v in spec.items() if k not in {
				"source_path", "schema_version", "rank_by", "confidence", "secret", "promptable", "cacheable"}},
		))
	return artifacts


def accepted_context_contract(tool_metadata: Dict[str, Any], artifact_type: str) -> Dict[str, Any]:
	input_contract=tool_metadata.get("input_contract") or {}
	accepted=input_contract.get("accepted_context") or {}
	if isinstance(accepted, dict):
		value=accepted.get(artifact_type)
		if isinstance(value, dict):
			return value
		if value is True:
			return {}
	return {}


def required_artifacts(tool_metadata: Dict[str, Any]) -> List[str]:
	return [artifact for artifact in _as_list(tool_metadata.get("requires")) if artifact not in _INTRINSIC_CONTEXT_ARTIFACTS]


def accepted_context_artifacts(tool_metadata: Dict[str, Any]) -> List[str]:
	input_contract=tool_metadata.get("input_contract") or {}
	accepted=input_contract.get("accepted_context") or {}
	if not isinstance(accepted, dict):
		return []
	return [artifact for artifact in _as_list(accepted.keys()) if artifact not in _INTRINSIC_CONTEXT_ARTIFACTS]


def admissible_context_artifacts(tool_metadata: Dict[str, Any]) -> List[str]:
	return _dedupe([*required_artifacts(tool_metadata), *accepted_context_artifacts(tool_metadata)])


def optional_materialization_artifacts(tool_metadata: Dict[str, Any], *, scoped: bool) -> List[str]:
	if not scoped:
		return []
	required=set(required_artifacts(tool_metadata))
	optional=[]
	for artifact_type in accepted_context_artifacts(tool_metadata):
		if artifact_type in required:
			continue
		contract=accepted_context_contract(tool_metadata, artifact_type)
		mode=str(contract.get("mode") or contract.get("requirement") or "").strip().lower()
		if mode in {"optional_when_scoped", "scope_optional", "optional"}:
			optional.append(artifact_type)
	return optional


def provided_artifacts(tool_metadata: Dict[str, Any]) -> List[str]:
	return _as_list(tool_metadata.get("provides"))


def _default_payload(parsed: Any) -> Any:
	if isinstance(parsed, dict) and "data" in parsed:
		return parsed.get("data")
	return parsed


def _parse_result_content(content: Any) -> Any:
	if isinstance(content, (dict, list)):
		return content
	if not isinstance(content, str):
		return content
	try:
		return json.loads(content)
	except json.JSONDecodeError:
		return None


def _as_list(value: Any) -> List[str]:
	if not value:
		return []
	if isinstance(value, str):
		return [value]
	if isinstance(value, Iterable):
		return [str(item) for item in value if item]
	return []


def _dedupe(values: Iterable[str]) -> List[str]:
	result=[]
	seen=set()
	for value in values:
		text=str(value or "").strip()
		if not text or text in seen:
			continue
		seen.add(text)
		result.append(text)
	return result


def _positive_int(value: Any) -> Optional[int]:
	try:
		parsed=int(value)
	except (TypeError, ValueError):
		return None
	return parsed if parsed > 0 else None


def _optional_float(value: Any) -> Optional[float]:
	try:
		return float(value)
	except (TypeError, ValueError):
		return None


def _ranked_items(items: List[Any], rank_by: Optional[str], prefer: str) -> List[Any]:
	if prefer != "top_ranked" or not rank_by:
		return items

	def score(item: Any) -> float:
		value=get_path(item, rank_by)
		try:
			return float(value)
		except (TypeError, ValueError):
			return 0.0

	return sorted(items, key=score, reverse=True)


def _limit_items(payload: Any, max_items: int, rank_by: Optional[str], prefer: str) -> tuple[Any, bool]:
	if isinstance(payload, list):
		items=_ranked_items(payload, rank_by, prefer)
		return items[:max_items], len(items) > max_items
	if isinstance(payload, dict):
		for key in ("chunks", "results", "items"):
			value=payload.get(key)
			if isinstance(value, list):
				next_payload=copy.deepcopy(payload)
				items=_ranked_items(value, rank_by, prefer)
				next_payload[key]=items[:max_items]
				return next_payload, len(items) > max_items
	return payload, False


def _limit_tokens(payload: Any, max_tokens: int, rank_by: Optional[str], prefer: str) -> tuple[Any, bool]:
	if estimate_payload_tokens(payload, json_serialize=True) <= max_tokens:
		return payload, False
	if isinstance(payload, list):
		items=_ranked_items(payload, rank_by, prefer)
		selected=[]
		for item in items:
			candidate=selected + [item]
			if estimate_payload_tokens(candidate, json_serialize=True) > max_tokens:
				break
			selected=candidate
		return selected, len(selected) < len(items)
	if isinstance(payload, dict):
		for key in ("chunks", "results", "items"):
			value=payload.get(key)
			if isinstance(value, list):
				next_payload=copy.deepcopy(payload)
				next_payload[key], truncated=_limit_tokens(value, max_tokens, rank_by, prefer)
				return next_payload, truncated
	return _truncate_scalar(payload, max_tokens), True


def _truncate_scalar(payload: Any, max_tokens: int) -> Any:
	max_chars=max_tokens * 4
	if isinstance(payload, str):
		return payload[:max_chars]
	try:
		text=json.dumps(payload, ensure_ascii=False, default=str)
	except TypeError:
		text=str(payload)
	return text[:max_chars]
