"""Build public CE responses for exact response-cache hits."""

from typing import Any, Dict

from context_engine.cache.response.strategy_metadata import cache_context_strategy
from context_engine.models.mcp_response import (
    CacheMetadata,
    CEResponseData,
    InternalResponseBundle,
    TokenUsageSummary,
    build_structured_data,
    extract_source_refs,
    extract_tools_used,
)
from context_engine.models.request import Request


def build_exact_cache_hit_bundle(
    *,
    request: Request,
    trace_id: str,
    cached: Dict[str, Any],
    cache_check_time_ms: float,
    recipe_name: str | None = None,
) -> InternalResponseBundle:
    """Return the public response bundle for an exact cache hit."""
    response_text = cached.get("response", "")
    response_mode = cached.get("response_mode") or "auto"
    tool_results = cached.get("tool_results", [])
    return InternalResponseBundle(
        public=CEResponseData(
            request_id=getattr(request, "request_id", None),
            trace_id=trace_id,
            response=response_text,
            response_mode=response_mode,
            structured_data=build_structured_data(response_text, response_mode),
            tools_used=extract_tools_used(tool_results),
            sources=extract_source_refs(tool_results),
            token_usage=TokenUsageSummary(),
            context_strategy=cache_context_strategy(
                cache_tier="exact",
                cache_hit=True,
                base=cached.get("context_strategy"),
                request=request,
                cached=cached,
                recipe_name=recipe_name,
            ),
            execution_warnings=[],
            debug_logs=["Exact cache hit - full pipeline skipped"]
            if request.debug
            else [],
            cache=CacheMetadata(
                hit=True,
                tier="exact",
                check_time_ms=cache_check_time_ms,
                service_time_ms=0.0,
            ),
        ),
        tool_messages=[],
    )
