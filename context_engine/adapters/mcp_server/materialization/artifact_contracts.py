"""Metadata-declared artifact contracts for MCP Server tools."""

from __future__ import annotations

from typing import Any, Iterable, List

_INTRINSIC_CONTEXT_ARTIFACTS = {"request_context"}


def accepted_context_contract(tool_metadata: dict[str, Any], artifact_type: str) -> dict[str, Any]:
	input_contract = tool_metadata.get("input_contract") or {}
	accepted = input_contract.get("accepted_context") or {}
	if isinstance(accepted, dict):
		value = accepted.get(artifact_type)
		if isinstance(value, dict):
			return value
		if value is True:
			return {}
	return {}


def required_context_artifacts(tool_metadata: dict[str, Any]) -> List[str]:
	"""Return accepted context artifacts declared as hard requirements."""
	required = set(required_artifacts(tool_metadata))
	artifacts = []
	for artifact_type in accepted_context_artifacts(tool_metadata):
		if artifact_type in required:
			continue
		contract = accepted_context_contract(tool_metadata, artifact_type)
		mode = str(contract.get("mode") or contract.get("requirement") or "").strip().lower()
		if bool(contract.get("required")) or mode == "required":
			artifacts.append(artifact_type)
	return artifacts


def required_artifacts(tool_metadata: dict[str, Any]) -> List[str]:
	return [artifact for artifact in _as_list(tool_metadata.get("requires")) if artifact not in _INTRINSIC_CONTEXT_ARTIFACTS]


def accepted_context_artifacts(tool_metadata: dict[str, Any]) -> List[str]:
	input_contract = tool_metadata.get("input_contract") or {}
	accepted = input_contract.get("accepted_context") or {}
	if not isinstance(accepted, dict):
		return []
	return [artifact for artifact in _as_list(accepted.keys()) if artifact not in _INTRINSIC_CONTEXT_ARTIFACTS]


def admissible_context_artifacts(tool_metadata: dict[str, Any]) -> List[str]:
	return _dedupe([*required_artifacts(tool_metadata), *accepted_context_artifacts(tool_metadata)])


def optional_materialization_artifacts(tool_metadata: dict[str, Any], *, scoped: bool) -> List[str]:
	if not scoped:
		return []
	required = set(required_artifacts(tool_metadata))
	optional = []
	for artifact_type in accepted_context_artifacts(tool_metadata):
		if artifact_type in required:
			continue
		contract = accepted_context_contract(tool_metadata, artifact_type)
		mode = str(contract.get("mode") or contract.get("requirement") or "").strip().lower()
		if mode in {"optional_when_scoped", "scope_optional", "optional"}:
			optional.append(artifact_type)
	return optional


def provided_artifacts(tool_metadata: dict[str, Any]) -> List[str]:
	return _as_list(tool_metadata.get("provides"))


def _as_list(value: Any) -> List[str]:
	if not value:
		return []
	if isinstance(value, str):
		return [value]
	if isinstance(value, Iterable):
		return [str(item) for item in value if item]
	return []


def _dedupe(values: Iterable[str]) -> List[str]:
	result = []
	seen = set()
	for value in values:
		text = str(value or "").strip()
		if not text or text in seen:
			continue
		seen.add(text)
		result.append(text)
	return result
