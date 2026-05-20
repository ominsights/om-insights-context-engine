# context_engine/cache/interceptor.py
"""
Cache Interceptor — public response-cache facade for the Context Engine.

Layer 0: Provider Prefix Cache (automatic — OpenAI/Anthropic handle it)
  → Handled by message ordering in MessageBuilder, not here.

Layer 1: Retrieval Cache (tool result caching in MCPToolCache)
  → Handled inside the MCP tool stage, not here.

Layer 2: Response Cache (this interceptor)
  → Catches page refreshes, double-submits, browser back/forward.
  → Can continue safe session-semantic hits through the service.

Design principles:
- Cache is a performance optimization, not a reliability layer.
- On cache failure: skip cache, hit LLM (never return stale/approximate answers).
- Professional users rely on answers — wrong answers are worse than slow answers.
- When disabled, acts as a transparent passthrough with zero overhead.
- Exact response-cache hits are the only path that skips the full pipeline.
  Layer 0 and Layer 1 reduce cost/latency within the pipeline, not around it.
"""

import asyncio
import time
from typing import Any, Dict, List, Optional

from context_engine.cache.core.cache_scope import CacheScope
from context_engine.cache.response.hit_response_builder import (
    build_exact_cache_hit_bundle,
)
from context_engine.cache.response.strategy_metadata import merge_cache_strategy
from context_engine.cache.response.write_back import (
    cache_write_allowed,
    schedule_response_cache_write,
)
from context_engine.cache.exact_cache_hit_hooks import (
    build_exact_cache_hit_hook_payload,
    run_exact_cache_hit_hooks,
)
from context_engine.cache.request_enrichment import inject_recent_messages
from context_engine.cache.write_eligibility import is_response_cacheable
from context_engine.cache.protocols import ResponseCacheProtocol
from context_engine.models.mcp_response import (
    CacheMetadata,
    CEResponseData,
    InternalResponseBundle,
)
from context_engine.models.request import Request
from context_engine.pipeline.executors.post_llm.protocols import PostTurnHookProtocol
from context_engine.pipeline.protocols import ContextEngineRequestProcessorProtocol
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("cache-interceptor")


class CacheInterceptor:
    """
    Wraps the Context Engine pipeline with the Layer 2 response cache.

    On any cache error, falls through to the real service — never returns
    degraded answers.

    When ``enabled=False``, acts as a zero-overhead passthrough.
    """

    def __init__(
        self,
        service: ContextEngineRequestProcessorProtocol,
        semantic_cache_service: Optional[ContextEngineRequestProcessorProtocol] = None,
        tiered_cache: Optional[ResponseCacheProtocol] = None,
        enabled: bool = True,
        session_memory_store: Optional[Any] = None,
        post_turn_hooks: Optional[List[PostTurnHookProtocol]] = None,
        post_turn_hook_timeout_seconds: float = 5.0,
    ):
        self.service = service
        self.semantic_cache_service = semantic_cache_service
        self.cache = tiered_cache
        self.enabled = enabled and tiered_cache is not None
        self.recipe_name = getattr(getattr(service, "recipe", None), "name", None)
        self._session_store = session_memory_store
        self.post_turn_hooks = list(post_turn_hooks or [])
        self.post_turn_hook_timeout_seconds = max(
            0.1, float(post_turn_hook_timeout_seconds or 5.0)
        )

        if not self.enabled:
            logger.info("Cache DISABLED — passthrough mode (zero overhead)")
        else:
            logger.info("Cache enabled (Layer 2: exact + session semantic)")

    async def process_request(
        self, request: Request, trace_id: str = None
    ) -> InternalResponseBundle:
        """Process request with response-cache interception."""
        trace_id = trace_id or "unknown"
        interceptor_warnings = []
        selected_service = self.service
        cache_tier = None
        cache_hit = False
        semantic_service_missing = False

        self._drop_session_cache_payload(request)

        # ── PASSTHROUGH MODE (cache disabled) ────────────────────
        if not self.enabled:
            service_start = time.time()
            result = await self.service.process_request(request, trace_id)
            service_time = time.time() - service_start
            result.public.cache = CacheMetadata(
                hit=False,
                tier=None,
                check_time_ms=0.0,
                service_time_ms=service_time * 1000,
            )
            merge_cache_strategy(result.public, cache_hit=False, cache_tier=None)
            result.public.execution_warnings = list(
                result.public.execution_warnings or []
            )
            self._log_cache_routing_outcome(
                request=request,
                trace_id=trace_id,
                selected_recipe=self.recipe_name,
                cache_hit=False,
                cache_tier=None,
                cache_check_time_ms=0.0,
                service_time_ms=service_time * 1000,
                warning_codes=[],
            )
            return result

        # ── CACHE-ENABLED MODE ───────────────────────────────────
        scope = None
        cache_check_time = 0.0

        # Allow per-request cache bypass via execution policy or legacy metadata flag
        policy_raw = (request.metadata or {}).get("execution_policy")
        if isinstance(policy_raw, dict) and policy_raw.get("skip_cache"):
            skip_cache = True
        else:
            skip_cache = (request.metadata or {}).get("skip_cache", False)
        if skip_cache:
            logger.info(f"[{trace_id}] Cache bypassed via skip_cache flag")
            interceptor_warnings.append(
                {
                    "code": "CACHE_BYPASSED",
                    "message": "Cache bypassed via execution policy",
                    "stage": "cache_intercept",
                    "severity": "info",
                }
            )
        elif not getattr(request, "session_id", None):
            skip_cache = True
            logger.info(f"[{trace_id}] Cache bypassed because request has no concrete session_id")
            interceptor_warnings.append(
                {
                    "code": "CACHE_BYPASSED",
                    "message": "Cache bypassed because the request has no concrete session_id",
                    "stage": "cache_intercept",
                    "severity": "info",
                }
            )
        else:
            try:
                scope = CacheScope.from_request(request)
            except ValueError as error:
                skip_cache = True
                logger.warning(f"[{trace_id}] Cache bypassed because scope was incomplete: {error}")
                interceptor_warnings.append(
                    {
                        "code": "CACHE_BYPASSED",
                        "message": f"Cache bypassed because scope was incomplete: {error}",
                        "stage": "cache_intercept",
                        "severity": "warning",
                    }
                )

        # ── RESPONSE CACHE LOOKUP (Layer 2) ──────────────────────
        if not skip_cache and scope is not None:
            try:
                # Inject recent user messages for context-aware session cache matching.
                # This is a lightweight Redis read (~1ms) that enables the session cache
                # to distinguish one contextual follow-up from another.
                await inject_recent_messages(
                    request=request, session_store=self._session_store
                )

                cache_start = time.time()
                cached = await self.cache.get(request, scope)
                cache_check_time = time.time() - cache_start

                if cached:
                    tier = cached.get("cache_tier", "unknown")
                    logger.info(
                        f"[{trace_id}] Cache hit ({tier}) for business {request.business_id} "
                        f"session {request.session_id} "
                        f"(check_time: {cache_check_time * 1000:.2f}ms)"
                    )

                    if tier == "exact":
                        bundle = build_exact_cache_hit_bundle(
                            request=request,
                            trace_id=trace_id,
                            cached=cached,
                            cache_check_time_ms=cache_check_time * 1000,
                            recipe_name=self.recipe_name,
                        )
                        self._schedule_exact_cache_hit_hooks(
                            request=request,
                            trace_id=trace_id,
                            tier=tier,
                            cached=cached,
                            response=bundle.public,
                        )
                        self._log_cache_routing_outcome(
                            request=request,
                            trace_id=trace_id,
                            selected_recipe=self.recipe_name,
                            cache_hit=True,
                            cache_tier="exact",
                            cache_check_time_ms=cache_check_time * 1000,
                            service_time_ms=0.0,
                            warning_codes=[warning.get("code") for warning in interceptor_warnings],
                        )
                        return bundle
                    elif tier == "semantic":
                        valid, reason = self._validate_semantic_cache_payload(cached)
                        if not valid:
                            logger.warning(
                                f"[{trace_id}] Semantic cache payload rejected: {reason}"
                            )
                            interceptor_warnings.append(
                                {
                                    "code": "CACHE_BYPASSED",
                                    "message": f"Semantic cache payload rejected: {reason}",
                                    "stage": "cache_intercept",
                                    "severity": "warning",
                                }
                            )
                        else:
                            if self.semantic_cache_service is None:
                                semantic_service_missing = True
                            else:
                                self._attach_session_cache_payload(request, cached)
                                selected_service = self.semantic_cache_service
                                cache_tier = "semantic"
                                cache_hit = True

                if not cache_hit:
                    logger.debug(
                        f"[{trace_id}] Response cache miss for business {request.business_id} "
                        f"(check_time: {cache_check_time * 1000:.2f}ms)"
                    )

            except Exception as e:
                logger.warning(f"[{trace_id}] Cache read failed, skipping: {e}")
                interceptor_warnings.append(
                    {
                        "code": "CACHE_BYPASSED",
                        "message": f"Cache read failed: {e}",
                        "stage": "cache_intercept",
                        "severity": "warning",
                    }
                )

        if semantic_service_missing:
            raise RuntimeError(
                "CacheInterceptor semantic_cache_service is required for semantic cache hits"
            )

        # ── SERVICE CALL (full or semantic-continuation recipe) ──
        service_start = time.time()
        result = await selected_service.process_request(request, trace_id)
        service_time = time.time() - service_start

        # ── RESPONSE CACHE WRITE (fire-and-forget) ───────────────
        if is_response_cacheable(result) and not cache_hit and scope is not None:
            if not cache_write_allowed(request):
                logger.info(f"[{trace_id}] Cache write skipped via execution policy")
            else:
                schedule_response_cache_write(
                    cache=self.cache,
                    request=request,
                    scope=scope,
                    result=result,
                    service_time=service_time,
                    trace_id=trace_id,
                )

        # Add cache metadata to result
        result.public.cache = CacheMetadata(
            hit=cache_hit,
            tier=cache_tier,
            check_time_ms=cache_check_time * 1000,
            service_time_ms=service_time * 1000,
        )
        merge_cache_strategy(result.public, cache_hit=cache_hit, cache_tier=cache_tier)

        # Merge interceptor warnings into service warnings
        if interceptor_warnings:
            existing = list(result.public.execution_warnings or [])
            result.public.execution_warnings = interceptor_warnings + existing

        self._log_cache_routing_outcome(
            request=request,
            trace_id=trace_id,
            selected_recipe=getattr(getattr(selected_service, "recipe", None), "name", self.recipe_name),
            cache_hit=cache_hit,
            cache_tier=cache_tier,
            cache_check_time_ms=cache_check_time * 1000,
            service_time_ms=service_time * 1000,
            warning_codes=[warning.get("code") for warning in interceptor_warnings],
        )

        return result

    @staticmethod
    def _drop_session_cache_payload(request: Request) -> None:
        """Ensure only the interceptor can attach semantic-cache continuation input."""
        metadata = getattr(request, "metadata", None)
        if isinstance(metadata, dict):
            metadata.pop("session_cache_payload", None)

    @staticmethod
    def _attach_session_cache_payload(
        request: Request, payload: Dict[str, Any]
    ) -> None:
        if getattr(request, "metadata", None) is None:
            request.metadata = {}
        request.metadata["session_cache_payload"] = payload

    @staticmethod
    def _validate_semantic_cache_payload(payload: Any) -> tuple[bool, str | None]:
        if not isinstance(payload, dict):
            return False, "payload is not an object"
        response = payload.get("response")
        if response is not None and not isinstance(response, str):
            return False, "response is not a string"
        tool_results = payload.get("tool_results", [])
        if tool_results is not None and not isinstance(tool_results, list):
            return False, "tool_results is not a list"
        context_strategy = payload.get("context_strategy")
        if context_strategy is not None and not isinstance(context_strategy, dict):
            return False, "context_strategy is not an object"
        response_mode = payload.get("response_mode")
        if response_mode is not None and not isinstance(response_mode, str):
            return False, "response_mode is not a string"
        return True, None

    @staticmethod
    def _log_cache_routing_outcome(
        *,
        request: Request,
        trace_id: str,
        selected_recipe: str | None,
        cache_hit: bool,
        cache_tier: str | None,
        cache_check_time_ms: float,
        service_time_ms: float,
        warning_codes: list[str | None],
    ) -> None:
        logger.info(
            "Context Engine cache routing completed",
            event="ce_cache_routing_outcome",
            trace_id=trace_id,
            business_id=request.business_id,
            user_id=request.user_id,
            session_id=request.session_id,
            request_id=request.request_id,
            selected_recipe=selected_recipe,
            cache_hit=cache_hit,
            cache_tier=cache_tier,
            cache_check_time_ms=round(cache_check_time_ms, 2),
            service_time_ms=round(service_time_ms, 2),
            warning_codes=[code for code in warning_codes if code],
        )

    def _schedule_exact_cache_hit_hooks(
        self,
        *,
        request: Request,
        trace_id: str,
        tier: str,
        cached: Dict[str, Any],
        response: CEResponseData,
    ) -> None:
        """Dispatch lightweight hook events for cache hits that bypass the service."""
        if not self.post_turn_hooks:
            return
        payload = build_exact_cache_hit_hook_payload(
            request=request,
            trace_id=trace_id,
            tier=tier,
            cached=cached,
            response=response,
        )
        asyncio.create_task(
            run_exact_cache_hit_hooks(
                hooks=self.post_turn_hooks,
                hook_timeout_seconds=self.post_turn_hook_timeout_seconds,
                payload=payload,
            ),
            name=f"cache-hit-hooks:{request.request_id}",
        )

    async def invalidate_session(self, session_id: str) -> bool:
        """Invalidate cache entries for a session."""
        if not self.enabled or not self.cache:
            return False
        result = await self.cache.invalidate_session(session_id)
        return bool(result)

    async def invalidate_business(self, business_id: str) -> bool:
        """Invalidate all cache entries for a business across both tiers."""
        if not self.enabled or not self.cache:
            return False
        logger.info(f"Invalidating cache for business {business_id}")
        result = await self.cache.invalidate_business(business_id)
        return bool(result)

    async def get_cache_stats(self) -> Dict:
        """Get cache statistics."""
        if not self.enabled or not self.cache:
            return {"enabled": False}
        return await self.cache.get_stats()
