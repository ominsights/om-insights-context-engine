"""Deterministic policy for accidental broad internal document retrieval."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from context_engine.adapters.mcp_server.materialization.artifact_contracts import provided_artifacts
from context_engine.adapters.mcp_server.materialization.consumer_status import mark_blocked_tools
from context_engine.scope import (
    SCOPE_MODE_EMPTY_RECORD,
    SCOPE_MODE_GENERAL,
    broad_document_search_allowed,
    has_explicit_document_intent,
    request_scope_mode,
)


def enforce_broad_document_search_policy(
    client: Any,
    *,
    query: str,
    tool_calls: list[dict],
    tool_by_name: dict,
    active_tools: Any,
    mcp_context: Any,
    request_filters: dict | None = None,
) -> tuple[list[dict], list[dict]]:
    """Remove auto-selected internal document retrieval when scope did not allow it.

    This protects the product from accidental "search every uploaded document"
    behavior while keeping external research and explicit workspace-search
    intent available.
    """
    if not tool_calls:
        return tool_calls, []

    request = getattr(mcp_context, "request", None)
    if request is None and request_filters:
        request = SimpleNamespace(filters=request_filters, metadata={}, query=query)
    mode = request_scope_mode(request)
    active_identifiers = _normalized_set(active_tools)
    allowed = broad_document_search_allowed(request, mcp_context)
    if not allowed and mode == SCOPE_MODE_GENERAL:
        allowed = has_explicit_document_intent(query)

    kept: list[dict] = []
    blocked: list[str] = []
    for call in tool_calls:
        name = str(call.get("name") or "").strip()
        tool = tool_by_name.get(name)
        if not _is_internal_document_retrieval_tool(client, tool):
            kept.append(call)
            continue
        if mode == SCOPE_MODE_EMPTY_RECORD:
            if name:
                blocked.append(name)
            continue
        if _tool_was_explicitly_requested(client, tool, active_identifiers):
            kept.append(call)
            continue
        if allowed:
            kept.append(call)
            continue
        if name:
            blocked.append(name)

    if not blocked:
        _mark_broad_search_actual(mcp_context, allowed=allowed)
        return kept, []

    reason = "empty_record_scope" if mode == SCOPE_MODE_EMPTY_RECORD else "broad_document_search_not_requested"
    mark_blocked_tools(mcp_context, blocked, reason=reason)
    _mark_broad_search_actual(mcp_context, allowed=False)
    warning_code = "RECORD_SCOPE_EMPTY" if mode == SCOPE_MODE_EMPTY_RECORD else "BROAD_DOCUMENT_SEARCH_NOT_REQUESTED"
    message = (
        "Document retrieval was skipped because the selected record has no retrieval-ready linked documents"
        if mode == SCOPE_MODE_EMPTY_RECORD
        else "Broad document search was skipped because the user did not select a document, record, or workspace search"
    )
    return kept, [
        {
            "code": warning_code,
            "message": message,
            "stage": "tool_preparation",
            "severity": "warning",
            "tool_names": blocked,
        }
    ]


def _is_internal_document_retrieval_tool(client: Any, tool: Any) -> bool:
    """Identify internal document corpus retrieval from tool contract metadata."""
    if not tool:
        return False
    metadata = client._tool_metadata(tool)
    properties = client._tool_input_properties(tool)
    supports_internal_scope = bool({"document_id", "document_ids", "project_id"} & set(properties))
    provides_evidence = "evidence_chunks" in set(provided_artifacts(metadata))
    contract_role = str(metadata.get("contract_role") or "").strip().lower()
    category = client._tool_category(tool)
    metadata_identifies_provider = (
        provides_evidence
        or contract_role in {"evidence_provider", "evidence-producer", "producer"}
        or category in getattr(client, "retrieval_tool_categories", set())
    )
    return supports_internal_scope and metadata_identifies_provider


def _tool_was_explicitly_requested(client: Any, tool: Any, active_identifiers: set[str]) -> bool:
    if not active_identifiers:
        return False
    identifiers = {identifier.lower() for identifier in client._tool_identifiers(tool)}
    return bool(identifiers & active_identifiers)


def _mark_broad_search_actual(mcp_context: Any, *, allowed: bool) -> None:
    strategy = getattr(mcp_context, "context_strategy", None)
    if strategy:
        strategy.mark_actual(broad_document_search_allowed=allowed)


def _normalized_set(values: Any) -> set[str]:
    if not values:
        return set()
    if isinstance(values, str):
        values = [values]
    try:
        iterable = list(values)
    except TypeError:
        return set()
    return {str(value or "").strip().lower() for value in iterable if str(value or "").strip()}
