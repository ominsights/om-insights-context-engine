"""Generic structured extraction endpoint for service-to-service workflows.

This endpoint is vertical-agnostic. Business Service assembles the full prompt
(including any domain-specific instructions) and passes it here. CE only
orchestrates the pipeline — it does not know or care which vertical is calling.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request as FastAPIRequest

from context_engine.handler import process_structured_extraction_request
from context_engine.models.mcp_response import MCPResponse
from context_engine.security.auth import verify_api_key
from context_engine.security.request_guards import require_concrete_user_identity
from context_engine.pipeline.recipes.structured_extraction.models import StructuredExtractionRequest
from context_engine.pipeline.recipes.structured_extraction.request_builder import build_structured_extraction_request
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine")
router = APIRouter(tags=["structured-extraction"])


@router.post(
    "/v1/context-engine/extract",
    dependencies=[Depends(verify_api_key)],
)
async def extract_structured(
    body: StructuredExtractionRequest,
    request: FastAPIRequest,
):
    """Run a structured extraction through the CE pipeline.

    The calling service owns prompt assembly and response interpretation.
    CE provides orchestration: scoped tool execution, response normalization,
    and token tracking.
    """

    trace_id = getattr(request.state, "trace_id", None)
    require_concrete_user_identity(body, route_name="structured_extraction")

    ce_request = build_structured_extraction_request(body, trace_id=trace_id)

    try:
        response_bundle = await process_structured_extraction_request(ce_request, trace_id)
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
