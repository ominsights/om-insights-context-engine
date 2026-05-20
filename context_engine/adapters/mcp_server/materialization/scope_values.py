"""Trusted scope-value helpers for MCP artifact materialization."""

import re

from context_engine.scope import has_active_evidence_scope, request_filters


def request_document_scope_values(mcp_context) -> list[str]:
	request = getattr(mcp_context, "request", None)
	values = []
	filters = request_filters(request)
	values.extend(_list_value(filters.get("document_ids")))
	values.extend(_list_value(filters.get("document_id")))
	active_focus = (getattr(mcp_context, "memory", {}) or {}).get("active_focus")
	if isinstance(active_focus, dict):
		if active_focus.get("focus_type") == "multi_document":
			values.extend(active_focus.get("document_ids") or [])
		elif active_focus.get("focus_type") == "project":
			values.extend(active_focus.get("document_ids") or [])
	normalized = []
	seen = set()
	for value in values:
		text = str(value or "").strip()
		if not text or text in seen:
			continue
		seen.add(text)
		normalized.append(text)
	return normalized


def active_document_value(mcp_context) -> str | None:
	active_focus = (getattr(mcp_context, "memory", {}) or {}).get("active_focus")
	if isinstance(active_focus, dict) and active_focus.get("focus_type") == "document":
		value = active_focus.get("document_id")
		text = str(value or "").strip()
		return text or None
	return None


def active_project_value(mcp_context) -> str | None:
	active_focus = (getattr(mcp_context, "memory", {}) or {}).get("active_focus")
	if isinstance(active_focus, dict) and active_focus.get("focus_type") == "project":
		value = active_focus.get("project_id")
		text = str(value or "").strip()
		return text or None
	return None


def is_request_multi_document_overview(query: str, mcp_context) -> bool:
	document_values = request_document_scope_values(mcp_context)
	if len(document_values) <= 1:
		return False
	words = set(re.findall(r"\w+", (query or "").lower()))
	actions = {"summarize", "summary", "overview", "explain", "describe"}
	referents = {"all", "each", "every", "other", "them", "these", "those", "documents", "docs", "files"}
	has_document_reference = bool(words & referents) or any(word.startswith("doc") for word in words)
	has_overview_action = bool(words & actions)
	has_plural_reference = bool(words & referents)
	return has_document_reference and (has_overview_action or has_plural_reference)


def supports_document_list_scope(client, tool) -> bool:
	properties = client._tool_input_properties(tool)
	return "document_ids" in properties


def has_active_scope(mcp_context) -> bool:
	return has_active_evidence_scope(mcp_context)


def _list_value(value) -> list:
	if value is None:
		return []
	if isinstance(value, (list, tuple, set)):
		return list(value)
	return [value]
