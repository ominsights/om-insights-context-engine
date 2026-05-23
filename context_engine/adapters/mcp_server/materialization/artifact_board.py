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
from typing import Any, Dict, List, Optional

from context_engine.adapters.mcp_server.materialization.artifact_contracts import (
	accepted_context_contract,
	admissible_context_artifacts,
	provided_artifacts,
)
from context_engine.adapters.mcp_server.postprocessing.tool_result_prompt_safety import sanitize_artifact_payload_for_prompt
from shared_layer.utils import estimate_payload_tokens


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
	provides=provided_artifacts(tool_metadata)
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


def build_request_context_artifacts(*, request: Any, tool_calls: list[dict], tool_by_name: dict) -> List[ToolArtifact]:
	"""Seed request-scoped context artifacts explicitly declared by selected tools."""
	if request is None:
		return []
	artifacts: List[ToolArtifact] = []
	seen: set[str] = set()
	for call in tool_calls:
		tool = tool_by_name.get(call.get("name"))
		metadata = _tool_metadata(tool)
		for artifact_type in admissible_context_artifacts(metadata):
			contract = accepted_context_contract(metadata, artifact_type)
			if str(contract.get("source") or "").strip().lower() != "request_metadata":
				continue
			if artifact_type in seen:
				continue
			payload = _request_context_payload(request, artifact_type, contract)
			if payload in (None, "", [], {}):
				continue
			seen.add(artifact_type)
			artifacts.append(ToolArtifact(
				artifact_type=artifact_type,
				producer_tool="request_metadata",
				payload=payload,
				schema_version=str(contract.get("schema_version") or f"{artifact_type}.request.v1"),
				rank_by=contract.get("rank_by"),
				secret=bool(contract.get("secret", False)),
				promptable=bool(contract.get("promptable", True)),
				cacheable=False,
				metadata={"source": "request_metadata"},
			))
	return artifacts


def _request_context_payload(request: Any, artifact_type: str, contract: dict[str, Any]) -> Any:
	metadata = getattr(request, "metadata", None) or {}
	filters = getattr(request, "filters", None) or {}
	envelope = {
		"metadata": metadata,
		"filters": filters,
		"query": getattr(request, "query", None),
		"business_id": getattr(request, "business_id", None),
		"user_id": getattr(request, "user_id", None),
	}
	metadata_path = contract.get("metadata_path")
	if metadata_path:
		return get_path(metadata, str(metadata_path))
	source_path = contract.get("source_path")
	if source_path:
		return get_path(envelope, str(source_path))
	return metadata.get(artifact_type) if isinstance(metadata, dict) else None


def _tool_metadata(tool: Any) -> Dict[str, Any]:
	metadata = getattr(tool, "metadata", None) or {}
	if isinstance(metadata, dict):
		return metadata.get("mcp_tool", {}) or {}
	return {}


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
		return _compact_structured_mapping(payload, max_tokens), True
	if isinstance(payload, tuple):
		limited, truncated=_limit_tokens(list(payload), max_tokens, rank_by, prefer)
		return tuple(limited) if isinstance(limited, list) else limited, truncated
	return _truncate_scalar(payload, max_tokens), True


def _compact_structured_mapping(payload: Dict[str, Any], max_tokens: int) -> Dict[str, Any]:
	"""Compact a mapping while preserving the object type promised to MCP schemas."""
	compacted=copy.deepcopy(payload)
	# Preserve structure first: reduce large arrays, then long strings. This keeps
	# request-metadata artifacts such as matter_brief valid for object-typed schemas.
	for _ in range(64):
		if estimate_payload_tokens(compacted, json_serialize=True) <= max_tokens:
			return compacted
		if _halve_largest_list(compacted):
			continue
		if _halve_largest_string(compacted, min_chars=160):
			continue
		break
	return compacted


def _halve_largest_list(payload: Any) -> bool:
	path: list[Any] = []
	longest_len = 1

	def visit(node: Any, current: list[Any]) -> None:
		nonlocal path, longest_len
		if isinstance(node, list):
			if len(node) > longest_len:
				longest_len=len(node)
				path=list(current)
			for index, item in enumerate(node):
				visit(item, [*current, index])
		elif isinstance(node, dict):
			for key, value in node.items():
				visit(value, [*current, key])

	visit(payload, [])
	if not path:
		return False
	target=_get_mutable_path(payload, path)
	if not isinstance(target, list) or len(target) <= 1:
		return False
	del target[max(1, len(target) // 2):]
	return True


def _halve_largest_string(payload: Any, *, min_chars: int) -> bool:
	path: list[Any] = []
	longest_len = min_chars

	def visit(node: Any, current: list[Any]) -> None:
		nonlocal path, longest_len
		if isinstance(node, str):
			if len(node) > longest_len:
				longest_len=len(node)
				path=list(current)
		elif isinstance(node, list):
			for index, item in enumerate(node):
				visit(item, [*current, index])
		elif isinstance(node, dict):
			for key, value in node.items():
				visit(value, [*current, key])

	visit(payload, [])
	if not path:
		return False
	parent=_get_mutable_path(payload, path[:-1])
	key=path[-1]
	if isinstance(parent, dict) and isinstance(parent.get(key), str):
		parent[key]=parent[key][:max(min_chars, len(parent[key]) // 2)]
		return True
	if isinstance(parent, list) and isinstance(key, int) and isinstance(parent[key], str):
		parent[key]=parent[key][:max(min_chars, len(parent[key]) // 2)]
		return True
	return False


def _get_mutable_path(payload: Any, path: list[Any]) -> Any:
	current=payload
	for key in path:
		if isinstance(current, dict):
			current=current.get(key)
		elif isinstance(current, list) and isinstance(key, int):
			current=current[key]
		else:
			return None
	return current


def _truncate_scalar(payload: Any, max_tokens: int) -> Any:
	max_chars=max_tokens * 4
	if isinstance(payload, str):
		return payload[:max_chars]
	try:
		text=json.dumps(payload, ensure_ascii=False, default=str)
	except TypeError:
		text=str(payload)
	return text[:max_chars]
