"""Request construction helpers for structured extraction."""

from __future__ import annotations

from typing import Any

from context_engine.models.request import Request
from context_engine.pipeline.recipes.structured_extraction.models import (
    StructuredExtractionRequest,
)


def build_structured_extraction_request(
    body: StructuredExtractionRequest,
    *,
    trace_id: str | None,
) -> Request:
    """Build the internal CE request for a structured extraction call."""

    filters = _scope_filters(body)
    metadata = metadata_with_execution_policy(body)
    filters["token_budget"] = metadata["effective_token_budget"]

    return Request(
        request_id=body.request_id or f"extract-{body.domain}-{trace_id or 'unknown'}",
        business_id=body.business_id,
        user_id=body.user_id,
        domain=body.domain,
        tier=body.tier,
        active_tools=body.active_tools or None,
        query=body.query,
        filters=filters,
        metadata=metadata,
        response_mode=body.response_mode,
        debug=False,
    )


def metadata_with_execution_policy(body: StructuredExtractionRequest) -> dict[str, Any]:
    """Return request metadata with extraction policy defaults applied."""

    metadata = dict(body.metadata or {})
    policy = dict(metadata.get("execution_policy") or {})
    effective_budget = _effective_token_budget(body.token_budget)
    policy.setdefault("max_response_tokens", effective_budget)
    if body.active_tools:
        policy.setdefault("allowed_tools", list(body.active_tools))
        policy.setdefault("max_tool_calls", max(5, len(body.active_tools) + 4))
    metadata["execution_policy"] = policy
    metadata["token_budget"] = body.token_budget
    metadata["effective_token_budget"] = effective_budget
    return metadata


def _scope_filters(body: StructuredExtractionRequest) -> dict[str, Any]:
    filters: dict[str, Any] = {}
    if body.project_id:
        filters["project_id"] = body.project_id
    if "document_ids" in body.model_fields_set:
        filters["document_ids"] = body.document_ids
    elif body.document_ids:
        filters["document_ids"] = body.document_ids
    return filters


def _effective_token_budget(token_budget: int) -> int:
    if token_budget == -1:
        return 16000
    return min(max(int(token_budget or 4000), 100), 16000)
