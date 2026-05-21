"""Fire-and-forget response-cache write helpers."""

import asyncio
import copy
from typing import Any

from context_engine.cache.response.strategy_metadata import cache_safe_context_strategy
from context_engine.cache.response.tool_result_projection import cache_safe_tool_results
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("cache-interceptor")


def cache_write_allowed(request: Any) -> bool:
    """Return whether request policy allows response-cache writes."""
    policy_raw = (getattr(request, "metadata", None) or {}).get("execution_policy")
    if isinstance(policy_raw, dict):
        return policy_raw.get("cache_write", True)
    return True


def schedule_response_cache_write(
    *,
    cache: Any,
    request: Any,
    scope: Any,
    result: Any,
    service_time: float,
    trace_id: str,
) -> None:
    """Snapshot response values and schedule a non-blocking cache write."""
    raw_tool_results = copy.deepcopy(list(result.tool_messages or []))
    ai_response = str(result.public.response or "")
    response_mode = result.public.response_mode
    context_strategy = cache_safe_context_strategy(
        copy.deepcopy(dict(result.public.context_strategy or {}))
    )

    async def _write_cache():
        try:
            scored_tool_results = cache_safe_tool_results(raw_tool_results, ai_response)
            await cache.set(
                request=request,
                scope=scope,
                response=ai_response,
                response_mode=response_mode,
                tool_results=scored_tool_results,
                context_strategy=context_strategy,
                metadata={
                    "business_id": request.business_id,
                    "session_id": request.session_id,
                    "trace_id": trace_id,
                    "service_time": service_time,
                },
            )
        except Exception as e:
            logger.warning(f"[{trace_id}] Cache write failed: {e}")

    asyncio.create_task(_write_cache())
