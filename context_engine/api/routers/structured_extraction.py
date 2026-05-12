"""Generic structured extraction endpoint for service-to-service workflows.

This endpoint is vertical-agnostic. Business Service assembles the full prompt
(including any domain-specific instructions) and passes it here. CE only
orchestrates the pipeline — it does not know or care which vertical is calling.
"""

from __future__ import annotations

import os
from typing import Any, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Request as FastAPIRequest
from pydantic import BaseModel, Field

from context_engine.handler import process_request
from context_engine.models.mcp_response import MCPResponse
from context_engine.models.request import Request
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine")
router = APIRouter(tags=["structured-extraction"])
_CE_API_KEY = os.environ.get("CE_API_KEY", "")


async def _verify_api_key(x_api_key: str = Header(default="", alias="X-API-Key")):
    if _CE_API_KEY and x_api_key != _CE_API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized — missing or invalid X-API-Key header")


class StructuredExtractionRequest(BaseModel):
    """Generic structured extraction request payload.

    BS assembles the full prompt and passes it as `query`. CE treats it as
    an opaque instruction string and routes it through the standard pipeline.
    """

    business_id: str = Field(min_length=3, max_length=100)
    user_id: str | None = Field(default=None, max_length=100)
    domain: str = Field(default="all", max_length=50, description="Metadata-only domain tag; not a code branch.")
    tier: Literal["free", "pro", "enterprise"] = "free"
    document_ids: list[str] | None = Field(default=None, max_length=50)
    project_id: str | None = Field(default=None, max_length=120)
    query: str = Field(min_length=1, description="Full prompt assembled by the calling service.")
    response_mode: Literal["auto", "summary", "tabular", "detailed", "raw_json"] = "raw_json"
    token_budget: int = Field(default=4000, ge=-1, le=128000)
    active_tools: list[str] = Field(default_factory=list, max_length=10)
    request_id: str | None = Field(default=None, max_length=100)
    metadata: dict[str, Any] = Field(default_factory=dict, description="Opaque tracing/context metadata.")


@router.post(
    "/v1/context-engine/extract",
    dependencies=[Depends(_verify_api_key)],
)
async def extract_structured(
    body: StructuredExtractionRequest,
    request: FastAPIRequest,
):
    """Run a structured extraction through the CE pipeline.

    The calling service owns prompt assembly and response interpretation.
    CE provides orchestration: tool execution, LLM invocation, and token tracking.
    """

    trace_id = getattr(request.state, "trace_id", None)

    # Build filters from request metadata. Preserve an explicitly empty
    # document_ids list as an empty scope; it must not become all-business search.
    filters: dict[str, Any] = {}
    if body.project_id:
        filters["project_id"] = body.project_id
    if "document_ids" in body.model_fields_set:
        filters["document_ids"] = body.document_ids
    elif body.document_ids:
        filters["document_ids"] = body.document_ids

    metadata = _metadata_with_execution_policy(body)
    filters["token_budget"] = metadata["effective_token_budget"]

    ce_request = Request(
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

    try:
        response_bundle = await process_request(ce_request, trace_id)
    except Exception as exc:
        logger.warning(
            "Structured extraction failed",
            component="StructuredExtractionRouter",
            operation="structured_extraction",
            business_id=body.business_id,
            domain=body.domain,
            error_type=type(exc).__name__,
        )
        # `success=True` means the CE HTTP envelope was produced successfully.
        # The extraction operation itself failed and is represented by
        # `data.status=failed` so BS can complete the run without treating this
        # as a transport outage.
        return MCPResponse(
            success=True,
            data={
                "status": "failed",
                "reason": "Context Engine extraction failed",
                "response": None,
                "structured_data": None,
                "token_usage": None,
                "model_name": None,
                "degradation_level": "full",
                "degraded_reason": "pipeline_error",
            },
        )

    public = response_bundle.public
    token_usage = public.token_usage.model_dump() if public.token_usage else None
    context_actual = (public.context_strategy or {}).get("actual") or {}
    structured = public.structured_data if isinstance(public.structured_data, dict) else {}
    status = structured.get("status") or "completed"
    degradation_level = structured.get("degradation_level") or ("full" if status == "failed" else "none")

    return MCPResponse(
        success=True,
        data={
            "status": status,
            "response": public.response,
            "structured_data": public.structured_data,
            "token_usage": token_usage,
            "model_name": context_actual.get("llm_model_label") or context_actual.get("model"),
            "degradation_level": degradation_level,
            "degraded_reason": structured.get("degraded_reason"),
        },
    )


def _metadata_with_execution_policy(body: StructuredExtractionRequest) -> dict[str, Any]:
    metadata = dict(body.metadata or {})
    policy = dict(metadata.get("execution_policy") or {})
    effective_budget = _effective_token_budget(body.token_budget)
    policy.setdefault("max_response_tokens", effective_budget)
    if body.active_tools:
        policy.setdefault("allowed_tools", list(body.active_tools))
        # Allow the requested template tool plus one retrieval/materialization call.
        policy.setdefault("max_tool_calls", max(2, len(body.active_tools) + 1))
    metadata["execution_policy"] = policy
    metadata["token_budget"] = body.token_budget
    metadata["effective_token_budget"] = effective_budget
    return metadata


def _effective_token_budget(token_budget: int) -> int:
    if token_budget == -1:
        return 16000
    return min(max(int(token_budget or 4000), 100), 16000)
