"""Canonical request signatures for cache contract isolation."""

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict, Iterable

from context_engine.scope import trusted_document_filenames


_RESPONSE_POLICY_KEYS=frozenset({
	"allowed_tools",
	"blocked_tools",
	"max_tool_calls",
	"tool_stage_deadline_seconds",
	"require_tool",
	"must_cite",
	"max_response_tokens",
	"llm_tier",
})
_KB_METADATA_KEYS=(
	"kb_entry_ids",
	"selected_kb_entry_ids",
	"knowledge_base_entry_ids",
)


@dataclass(frozen=True)
class RequestExecutionSignature:
	"""Stable hash of non-query request fields that affect cached response correctness."""

	signature_hash: str
	component_names: tuple[str, ...]

	@classmethod
	def for_response_cache(cls, request: Any) -> "RequestExecutionSignature":
		"""Build the signature used by response-level exact and session-semantic caches."""
		metadata=getattr(request, "metadata", None) or {}
		policy=metadata.get("execution_policy") if isinstance(metadata, dict) else {}
		policy_subset={}
		if isinstance(policy, dict):
			policy_subset={key: policy.get(key) for key in sorted(_RESPONSE_POLICY_KEYS) if key in policy}

		components={
			"active_tools": _normalized_sequence(getattr(request, "active_tools", None)),
			"data_type": getattr(request, "data_type", None),
			"document_filenames": _normalized_sequence(trusted_document_filenames(request)),
			"domain": getattr(request, "domain", None),
			"filters": getattr(request, "filters", None) or {},
			"kb_entry_ids": _metadata_values(metadata, _KB_METADATA_KEYS),
			"policy": policy_subset,
			"preferences": getattr(request, "preferences", None) or {},
			"record_context": _record_context_signature(request, metadata),
			"region": getattr(request, "region", None),
			"response_mode": getattr(request, "response_mode", None) or "auto",
			"tier": getattr(request, "tier", None),
		}
		return cls.from_components(components)

	@classmethod
	def from_components(cls, components: Dict[str, Any]) -> "RequestExecutionSignature":
		"""Hash canonicalized components without exposing raw values in cache logs."""
		normalized=_normalize_value(components)
		payload=json.dumps(normalized, sort_keys=True, separators=(",", ":"), default=str)
		component_names=tuple(sorted(key for key, value in normalized.items() if not _is_empty(value)))
		return cls(
			signature_hash=hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16],
			component_names=component_names,
		)

	@property
	def key_suffix(self) -> str:
		"""Short cache-key suffix. Always present to avoid legacy key collisions."""
		return f"sig_{self.signature_hash}"

	@property
	def is_empty(self) -> bool:
		return not self.component_names


def _metadata_values(metadata: Dict[str, Any], keys: Iterable[str]) -> list[str]:
	for key in keys:
		value=metadata.get(key) if isinstance(metadata, dict) else None
		values=_normalized_sequence(value)
		if values:
			return values
	return []


def _record_context_signature(request: Any, metadata: Dict[str, Any]) -> Dict[str, Any]:
	"""Return compact selected-record cache inputs.

	When Business Service supplies a record_context_hash, the full prompt packet
	is intentionally excluded from the cache signature. This avoids huge cache
	keys while still preventing cross-record or stale-context cache hits.
	"""
	record_hash=str((metadata or {}).get("record_context_hash") or "").strip()
	record_version=str((metadata or {}).get("record_context_version") or "").strip()
	record_scope=metadata.get("record_scope") if isinstance(metadata, dict) else {}
	if record_hash and record_version:
		return {
			"record_context_hash": record_hash,
			"record_context_version": record_version,
			"record_scope": record_scope if isinstance(record_scope, dict) else {},
		}
	return getattr(request, "record_context", None) or {}


def _normalized_sequence(value: Any) -> list[str]:
	if value is None:
		return []
	if isinstance(value, (list, tuple, set)):
		values=value
	else:
		values=[value]
	normalized=[]
	seen=set()
	for item in values:
		text=str(item).strip()
		if text and text not in seen:
			seen.add(text)
			normalized.append(text)
	return sorted(normalized)


def _normalize_value(value: Any) -> Any:
	if isinstance(value, dict):
		return {str(k): _normalize_value(v) for k, v in sorted(value.items()) if not _is_empty(v)}
	if isinstance(value, (list, tuple, set)):
		return [_normalize_value(v) for v in value if not _is_empty(v)]
	return value


def _is_empty(value: Any) -> bool:
	return value is None or value == "" or value == [] or value == {}
