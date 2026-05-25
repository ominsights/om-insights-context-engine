"""Request scope-mode helpers for deterministic Ask AI evidence behavior.

Business Service derives ``metadata.scope_mode`` from trusted UI intent and
record resolution. Context Engine consumes it as generic evidence policy:
records, documents, and workspace search are product primitives, not vertical
nouns.
"""

from __future__ import annotations

from typing import Any

from context_engine.scope.evidence_scope import (
    has_concrete_evidence_scope,
    has_explicit_document_intent,
    request_filters,
)

SCOPE_MODE_GENERAL = "general"
SCOPE_MODE_DOCUMENT = "document"
SCOPE_MODE_RECORD = "record"
SCOPE_MODE_WORKSPACE_SEARCH = "workspace_search"
SCOPE_MODE_EMPTY_RECORD = "empty_record"
SCOPE_MODE_CONTINUED = "continued"

VALID_REQUEST_SCOPE_MODES = {
    SCOPE_MODE_GENERAL,
    SCOPE_MODE_DOCUMENT,
    SCOPE_MODE_RECORD,
    SCOPE_MODE_WORKSPACE_SEARCH,
    SCOPE_MODE_EMPTY_RECORD,
}


def request_metadata(request: Any) -> dict[str, Any]:
    """Return request metadata as a mutable-looking copy."""
    metadata = getattr(request, "metadata", None) or {}
    return dict(metadata) if isinstance(metadata, dict) else {}


def request_scope_mode(request: Any) -> str:
    """Return the trusted BS-derived scope mode, defaulting safely to general."""
    metadata = request_metadata(request)
    value = str(metadata.get("scope_mode") or "").strip().lower()
    if value in VALID_REQUEST_SCOPE_MODES:
        return value
    filters = request_filters(request)
    if filters.get("document_ids") == []:
        return SCOPE_MODE_EMPTY_RECORD
    if filters.get("document_id"):
        return SCOPE_MODE_DOCUMENT
    if filters.get("document_ids"):
        return SCOPE_MODE_RECORD
    if filters.get("project_id"):
        return SCOPE_MODE_RECORD
    return SCOPE_MODE_GENERAL


def workspace_search_intent(request: Any) -> bool:
    """Return True only when broad workspace document search was explicit."""
    metadata = request_metadata(request)
    return (
        request_scope_mode(request) == SCOPE_MODE_WORKSPACE_SEARCH
        or metadata.get("workspace_search_intent") is True
    )


def document_count_for_scope(request: Any, mcp_context: Any | None = None) -> int:
    """Count concrete document IDs visible to this turn without exposing them."""
    filters = request_filters(request)
    if filters.get("document_ids") == []:
        return 0
    values: list[Any] = []
    values.extend(_list_value(filters.get("document_ids")))
    values.extend(_list_value(filters.get("document_id")))

    active_focus = (getattr(mcp_context, "memory", {}) or {}).get("active_focus") if mcp_context else None
    if isinstance(active_focus, dict):
        values.extend(_list_value(active_focus.get("document_ids")))
        values.extend(_list_value(active_focus.get("document_id")))

    seen: set[str] = set()
    for value in values:
        text = str(value or "").strip()
        if text:
            seen.add(text)
    return len(seen)


def document_intent_without_scope(request: Any, mcp_context: Any | None = None) -> bool:
    """Detect document-seeking language when no executable document scope exists."""
    if has_concrete_evidence_scope(request, mcp_context):
        return False
    if workspace_search_intent(request):
        return False
    return has_explicit_document_intent(str(getattr(request, "query", "") or ""))


def broad_document_search_allowed(request: Any, mcp_context: Any | None = None) -> bool:
    """Return whether CE may run internal unscoped document retrieval."""
    mode = request_scope_mode(request)
    if mode == SCOPE_MODE_EMPTY_RECORD:
        return False
    if workspace_search_intent(request):
        return True
    if has_concrete_evidence_scope(request, mcp_context):
        return True
    if mode == SCOPE_MODE_GENERAL:
        return has_explicit_document_intent(str(getattr(request, "query", "") or ""))
    return False


def record_scope_identity(request: Any) -> dict[str, Any]:
    """Return response-safe generic record identity supplied by BS."""
    metadata = request_metadata(request)
    record_scope = metadata.get("record_scope")
    if not isinstance(record_scope, dict):
        return {}
    return {
        "record_scope_domain": _text_or_none(record_scope.get("domain")),
        "record_scope_kind": _text_or_none(record_scope.get("kind")),
        "record_scope_id": _text_or_none(record_scope.get("id")),
    }


def bounded_record_context_line(request: Any) -> str:
    """Build a short prompt-visible record context line from BS-owned labels."""
    metadata = request_metadata(request)
    context = metadata.get("record_scope_context")
    if not isinstance(context, dict):
        return ""
    label = _text_or_none(context.get("label") or context.get("title") or context.get("name"))
    kind = _text_or_none(context.get("kind")) or _text_or_none((metadata.get("record_scope") or {}).get("kind"))
    document_count = context.get("linked_document_count")
    try:
        document_count_text = str(max(0, int(document_count)))
    except (TypeError, ValueError):
        document_count_text = ""

    parts = []
    if kind and label:
        parts.append(f'{kind.title()} "{label}"')
    elif label:
        parts.append(f'"{label}"')
    elif kind:
        parts.append(kind.title())
    if document_count_text:
        suffix = "linked document" if document_count_text == "1" else "linked documents"
        parts.append(f"{document_count_text} {suffix}")
    coverage = _text_or_none(context.get("coverage_label"))
    if coverage:
        parts.append(coverage)
    if not parts:
        return ""
    line = "RECORD CONTEXT: " + " with ".join(parts[:2])
    if len(parts) > 2:
        line += f". {parts[2]}"
    return line[:500]


def _list_value(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def _text_or_none(value: Any) -> str | None:
    text = str(value or "").strip()
    return text or None
