"""Exact-cache-hit hook dispatch helpers."""

import asyncio
from typing import Any, Dict, List

from context_engine.cache.response.strategy_metadata import (
    cached_grounding_guard_result,
)
from context_engine.pipeline.executors.post_llm.protocols import PostTurnHookProtocol
from context_engine.models.mcp_response import CEResponseData
from context_engine.models.request import Request
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("cache-interceptor")


def build_exact_cache_hit_hook_payload(
    *,
    request: Request,
    trace_id: str,
    tier: str,
    cached: Dict[str, Any],
    response: CEResponseData,
) -> Dict[str, Any]:
    tool_results = list(cached.get("tool_results", []) or [])
    metadata = dict(request.metadata or {})
    execution_policy = (
        dict(metadata.get("execution_policy"))
        if isinstance(metadata.get("execution_policy"), dict)
        else {}
    )
    return {
        "event_name": "cache_hit_served",
        "request_id": request.request_id,
        "trace_id": trace_id,
        "business_id": request.business_id,
        "session_id": request.session_id,
        "conversation_id": request.conversation_id,
        "user_id": request.user_id,
        "query": request.query,
        "response_text": response.response,
        "response_mode": response.response_mode,
        "cache_tier": tier,
        "filters": dict(request.filters or {}),
        "metadata": metadata,
        "execution_policy": execution_policy,
        "active_tools": list(request.active_tools or []),
        "context_strategy": dict(response.context_strategy or {}),
        "grounding_guard_result": cached_grounding_guard_result(
            cached,
            request=request,
        ).model_dump(mode="json"),
        "tool_results": tool_results,
        "tool_result_count": len(tool_results),
    }


async def run_exact_cache_hit_hooks(
    *,
    hooks: List[PostTurnHookProtocol],
    hook_timeout_seconds: float,
    payload: Dict[str, Any],
) -> None:
    results = await asyncio.gather(
        *[
            run_exact_cache_hit_hook(
                hook=hook, payload=payload, timeout_seconds=hook_timeout_seconds
            )
            for hook in hooks
        ],
        return_exceptions=True,
    )
    succeeded = sum(1 for ok in results if ok is True)
    logger.info(
        "Cache-hit hook dispatch complete",
        event="cache_hit_hooks_complete",
        request_id=payload.get("request_id"),
        business_id=payload.get("business_id"),
        session_id=payload.get("session_id"),
        succeeded=succeeded,
        failed=len(results) - succeeded,
    )


async def run_exact_cache_hit_hook(
    *,
    hook: PostTurnHookProtocol,
    payload: Dict[str, Any],
    timeout_seconds: float,
) -> bool:
    hook_name = hook.__class__.__name__
    try:
        await asyncio.wait_for(
            hook.handle(event_name="cache_hit_served", payload=dict(payload)),
            timeout=timeout_seconds,
        )
        return True
    except Exception as e:
        logger.warning(
            f"Cache-hit hook failed: {hook_name}: {e}",
            event="cache_hit_hook_failed",
            hook=hook_name,
            request_id=payload.get("request_id"),
            business_id=payload.get("business_id"),
            session_id=payload.get("session_id"),
            error_type=type(e).__name__,
        )
        return False
