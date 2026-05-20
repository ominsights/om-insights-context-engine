"""Key-building and safe argument metadata helpers for MCP tool cache."""

import hashlib
import json
from typing import Any, Dict, Optional

from context_engine.observability.safe_payloads import text_log_meta


def tenant_cache_scope(business_id: Optional[str], user_id: Optional[str] = None) -> str:
	"""Return tenant/user-isolated cache scope without storing raw user IDs."""
	biz=str(business_id or "").strip()
	user=str(user_id or "").strip()
	if not biz:
		raise ValueError("Tool cache scope requires a concrete business_id")
	if not user:
		raise ValueError("Tool cache scope requires a concrete user_id")
	user_hash=hashlib.sha256(user.encode("utf-8")).hexdigest()[:16]
	return f"{biz}:user_{user_hash}"


def compute_exact_cache_key(
	cache_prefix: str,
	tool_name: str,
	tool_args: Dict[str, Any],
	business_id: Optional[str] = None,
	user_id: Optional[str] = None,
) -> str:
	"""Deterministic key for exact-match tools: business + tool + hash(args)."""
	biz=tenant_cache_scope(business_id, user_id)
	args_str=json.dumps(tool_args, sort_keys=True)
	args_hash=hashlib.sha256(args_str.encode()).hexdigest()[:16]
	return f"{cache_prefix}:{biz}:{tool_name}:{args_hash}"


def build_meta_key(
	cache_prefix: str,
	tool_name: str,
	tool_args: Dict[str, Any],
	business_id: str,
	user_id: Optional[str] = None,
) -> str:
	"""Metadata hash key for semantic scope: embeddings + timestamps only."""
	scope=tenant_cache_scope(business_id, user_id)
	return f"{cache_prefix}:sem_meta:{scope}:{tool_name}:{semantic_scope_suffix(tool_args)}"


def semantic_scope_suffix(tool_args: Dict[str, Any]) -> str:
	"""Scope semantic search-tool cache by retrieval-affecting filters."""
	scope_payload={
		"document_id": tool_args.get("document_id"),
		"document_ids": normalized_scope_values(tool_args.get("document_ids")),
		"project_id": tool_args.get("project_id"),
	}
	payload=json.dumps(scope_payload, sort_keys=True, default=str, separators=(",", ":"))
	return f"scope_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]}"


def normalized_scope_values(value: Any) -> list[str]:
	"""Normalize list-like retrieval scopes for deterministic hashing."""
	if value is None:
		return []
	if isinstance(value, (list, tuple, set)):
		values=value
	else:
		values=[value]
	return sorted({str(item).strip() for item in values if str(item).strip()})


def build_payload_key(entry_id: str) -> str:
	"""Separate key for the heavy semantic tool-result payload."""
	return f"tool_cache:sem_data:{entry_id}"


def query_hash(query_text: str) -> str:
	"""Hash query text for safe cache-hit logging."""
	return hashlib.sha256((query_text or "").encode("utf-8")).hexdigest()[:16]


def sanitize_args_for_cache_entry(tool_args: Dict[str, Any]) -> Dict[str, Any]:
	"""Keep exact-cache records useful without storing raw free text inputs."""
	safe: Dict[str, Any] = {}
	for key, value in (tool_args or {}).items():
		if key in {"query", "prompt", "document_text", "content", "text"} and isinstance(value, str):
			safe.update(text_log_meta(key, value))
		elif isinstance(value, str):
			if len(value) > 120:
				safe.update(text_log_meta(key, value))
			else:
				safe[key]=value
		elif isinstance(value, (int, float, bool)) or value is None:
			safe[key]=value
		elif isinstance(value, list):
			safe[f"{key}_count"]=len(value)
		elif isinstance(value, dict):
			safe[f"{key}_keys"]=sorted(str(k) for k in value.keys())[:20]
		else:
			safe[f"{key}_type"]=type(value).__name__
	return safe
