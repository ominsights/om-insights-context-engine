"""Generic record-context helpers for Ask AI.

Business Service owns record truth and sends bounded ``record_context`` source
blocks. Context Engine treats them as budgeted reference material without
learning vertical nouns such as matter, audit, engagement, or project.
"""

from __future__ import annotations

from typing import Any

from context_engine.scope.request_scope_mode import SCOPE_MODE_EMPTY_RECORD, SCOPE_MODE_RECORD, request_scope_mode


VALID_RECORD_SOURCE_TYPES = {
    "record_details",
    "record_summary",
    "record_events",
    "record_actions",
    "record_documents",
}


def record_context_payload(request: Any) -> dict[str, Any]:
    """Return the BS-owned record context payload, if present."""

    payload = getattr(request, "record_context", None) or {}
    return dict(payload) if isinstance(payload, dict) else {}


def record_context_source_blocks(request: Any) -> list[dict[str, Any]]:
    """Return prompt-safe source blocks in BS-provided order."""

    raw_blocks = record_context_payload(request).get("source_blocks")
    if not isinstance(raw_blocks, list):
        return []

    blocks: list[dict[str, Any]] = []
    for raw in raw_blocks:
        if not isinstance(raw, dict):
            continue
        source_type = str(raw.get("source_type") or "").strip().lower()
        if source_type not in VALID_RECORD_SOURCE_TYPES:
            continue
        content = str(raw.get("content") or "").strip()
        if not content:
            continue
        label = str(raw.get("label") or source_type.replace("_", " ").title()).strip()
        blocks.append(
            {
                "source_type": source_type,
                "label": label[:120],
                "content": content,
                "count": _safe_int(raw.get("count"), default=1),
            }
        )
    return blocks


def record_context_has_sources(request: Any) -> bool:
    """Return True when the selected record has any prompt-visible context."""

    return bool(record_context_source_blocks(request))


def record_context_has_non_document_sources(request: Any) -> bool:
    """Return True when record context contains facts/events/actions, not only doc availability."""

    return any(
        block.get("source_type") != "record_documents"
        for block in record_context_source_blocks(request)
    )


def record_context_should_stay_primary(request: Any) -> bool:
    """Return True when selected-record context should not be rewritten into document focus."""

    return (
        request_scope_mode(request) in {SCOPE_MODE_RECORD, SCOPE_MODE_EMPTY_RECORD}
        and record_context_has_non_document_sources(request)
    )


def record_context_source_types(request: Any) -> list[str]:
    """Return unique record-context source types for trace/UI labels."""

    seen: set[str] = set()
    types: list[str] = []
    for block in record_context_source_blocks(request):
        source_type = str(block.get("source_type") or "").strip()
        if source_type and source_type not in seen:
            seen.add(source_type)
            types.append(source_type)
    return types


def record_context_resources(request: Any) -> list[dict[str, Any]]:
    """Map record-context source blocks into SmartContextManager resources."""

    resources: list[dict[str, Any]] = []
    for block in record_context_source_blocks(request):
        source_type = str(block.get("source_type") or "record_context").strip()
        label = str(block.get("label") or source_type).strip()
        content = str(block.get("content") or "").strip()
        if not content:
            continue
        resources.append(
            {
                "name": label,
                "content": content,
                "source_kind": "record_context",
                "record_source_type": source_type,
            }
        )
    return resources


def _safe_int(value: Any, *, default: int = 0) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return default
