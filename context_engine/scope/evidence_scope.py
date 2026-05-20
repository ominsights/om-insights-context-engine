"""Request-scope helpers for document/project evidence contracts.

These helpers separate passive document availability from trusted user scope.
They are intentionally vertical-agnostic: scope is about where evidence may come
from, not what domain the evidence belongs to.
"""

from __future__ import annotations

import re
from typing import Any, Iterable


_EXPLICIT_DOCUMENT_INTENT_PATTERNS = (
    re.compile(r"\b(uploaded|attached|provided)\s+(doc|docs|document|documents|file|files|pdf|pdfs)\b", re.I),
    re.compile(r"\b(my|the|these|those|all)\s+uploaded\s+\w+\b", re.I),
    re.compile(r"\b(this|that|these|those|my|the)\s+(doc|docs|document|documents|file|files|pdf|pdfs|attachment|attachments)\b", re.I),
    re.compile(r"\b(in|from|according to|based on)\s+(the\s+)?(doc|docs|document|documents|file|files|pdf|pdfs|attachment|attachments)\b", re.I),
    re.compile(r"\b[\w.\-]+\.(?:pdf|docx|doc|txt|csv|xlsx|xls|pptx|md)\b", re.I),
)


def request_filters(request: Any) -> dict[str, Any]:
    value = getattr(request, "filters", None) or {}
    return dict(value) if isinstance(value, dict) else {}


def has_filter_scope(filters: dict[str, Any]) -> bool:
    """Return True only for executable document/project retrieval scope.

    ``matter_id`` is intentionally not sufficient here. Business Service owns
    matter resolution and must translate matter scope into concrete
    ``document_ids`` before CE/MCP may retrieve evidence.
    """
    if bool(filters.get("document_id")) or bool(filters.get("project_id")):
        return True
    if "document_ids" not in filters:
        return False
    value = filters.get("document_ids")
    if value == []:
        return True
    if value is None:
        return False
    values = value if isinstance(value, (list, tuple, set)) else [value]
    return any(str(item or "").strip() for item in values)


def has_active_document_scope(mcp_context: Any) -> bool:
    return has_active_evidence_scope(mcp_context)


def has_active_evidence_scope(mcp_context: Any) -> bool:
    active_focus = (getattr(mcp_context, "memory", {}) or {}).get("active_focus")
    if not isinstance(active_focus, dict):
        return False
    focus_type = active_focus.get("focus_type")
    if focus_type == "document":
        return bool(active_focus.get("document_id"))
    if focus_type == "multi_document":
        return bool(active_focus.get("document_ids"))
    if focus_type == "project":
        return bool(active_focus.get("project_id"))
    return False


def has_trusted_document_scope(request: Any) -> bool:
    filters = request_filters(request)
    return has_filter_scope(filters)


def has_concrete_evidence_scope(request: Any, mcp_context: Any | None = None) -> bool:
    if has_trusted_document_scope(request):
        return True
    return has_active_evidence_scope(mcp_context) if mcp_context is not None else False


def trusted_document_filenames(request: Any) -> list[str]:
    if not has_trusted_document_scope(request):
        return []
    return _normalized_strings(getattr(request, "document_filenames", None) or [])


def has_explicit_document_intent(query: str) -> bool:
    text = str(query or "").strip()
    if not text:
        return False
    return any(pattern.search(text) for pattern in _EXPLICIT_DOCUMENT_INTENT_PATTERNS)


def _normalized_strings(values: Iterable[Any]) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value or "").strip()
        if not text:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        normalized.append(text)
    return normalized
