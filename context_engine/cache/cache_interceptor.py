# context_engine/cache/cache_interceptor.py
"""
Cache interceptor — wraps ContextEngineService with tiered caching.

Design principles:
- Cache is a performance optimization, not a reliability layer
- On cache failure: skip cache, hit LLM (never return stale/approximate answers)
- No mutable shared state (thread-safe under concurrent requests)
- Professionals make legal/financial decisions — wrong answers are worse than slow answers
- When disabled, acts as a transparent passthrough with zero overhead
"""

import time
from typing import Dict, Optional

from context_engine.cache.cache_scope import CacheScope
from context_engine.cache.tiered_cache import TieredCache
from context_engine.models.request import Request
from context_engine.service.context_engine_service import ContextEngineService
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("cache-interceptor")

# Heuristic phrases indicating a tool failure / fallback response.
# These should NOT be cached — they'd poison the cache with unhelpful answers.
_FALLBACK_PHRASES = [
    "please upload",
    "please ensure that the documents",
    "please provide",
    "i will need to review",
    "could not find a relevant document",
    "unable to access",
    "i need to analyze the specific document",
]


class CacheInterceptor:
    """
    Interceptor that wraps ContextEngineService with tiered caching.

    Checks cache (Tier 1 exact → Tier 2 semantic) before service invocation
    and stores results after successful responses.

    On any cache error, falls through to the real service — never returns
    degraded answers.

    When ``enabled=False``, acts as a zero-overhead passthrough.
    """

    def __init__(
        self,
        service: ContextEngineService,
        tiered_cache: Optional[TieredCache] = None,
        enabled: bool = True,
    ):
        self.service = service
        self.cache = tiered_cache
        self.enabled = enabled and tiered_cache is not None

        if not self.enabled:
            logger.info("Tiered cache DISABLED — passthrough mode (zero overhead)")
        else:
            logger.info("Tiered cache enabled (Tier 1: exact, Tier 2: semantic)")

    async def process_request(self, request: Request, trace_id: str = None) -> Dict:
        """Process request with tiered cache check."""
        trace_id = trace_id or "unknown"

        # ── PASSTHROUGH MODE (cache disabled) ────────────────────
        if not self.enabled:
            service_start = time.time()
            result = await self.service.process_request(request, trace_id)
            service_time = time.time() - service_start
            result["cache_hit"] = False
            result["cache_tier"] = None
            result["cache_check_time"] = 0.0
            result["service_time"] = service_time
            return result

        # ── CACHE-ENABLED MODE ───────────────────────────────────
        scope = CacheScope.from_request(request)
        cache_check_time = 0.0

        # Allow per-request cache bypass via metadata (for debugging/verification)
        skip_cache = (request.metadata or {}).get("skip_cache", False)
        if skip_cache:
            logger.info(f"[{trace_id}] Cache bypassed via skip_cache flag")

        # ── CACHE READ ───────────────────────────────────────────
        if not skip_cache:
            try:
                cache_start = time.time()
                cached = await self.cache.get(request.query, scope)
                cache_check_time = time.time() - cache_start

                if cached:
                    tier = cached.get("cache_tier", "unknown")
                    logger.info(
                        f"[{trace_id}] Cache hit ({tier}) for business {request.business_id} "
                        f"(check_time: {cache_check_time * 1000:.2f}ms)"
                    )
                    return {
                        "response": cached.get("response", ""),
                        "response_mode": cached.get("response_mode"),
                        "debug_logs": [],
                        "cache_hit": True,
                        "cache_tier": tier,
                        "cache_check_time": cache_check_time,
                        "similarity_score": cached.get("similarity_score"),
                    }

                logger.info(
                    f"[{trace_id}] Cache miss for business {request.business_id} "
                    f"(check_time: {cache_check_time * 1000:.2f}ms)"
                )

            except Exception as e:
                logger.warning(f"[{trace_id}] Cache read failed, skipping: {e}")

        # ── SERVICE CALL ─────────────────────────────────────────
        service_start = time.time()
        result = await self.service.process_request(request, trace_id)
        service_time = time.time() - service_start

        # ── CACHE WRITE (fire-and-forget, never blocks response) ──
        if self._should_cache(result):
            import asyncio

            async def _write_cache():
                try:
                    await self.cache.set(
                        query=request.query,
                        scope=scope,
                        response=result.get("response", ""),
                        response_mode=result.get("response_mode"),
                        metadata={
                            "business_id": request.business_id,
                            "session_id": request.session_id,
                            "conversation_id": request.conversation_id,
                            "trace_id": trace_id,
                            "service_time": service_time,
                        },
                    )
                    logger.info(
                        f"[{trace_id}] Cached response for business {request.business_id}"
                    )
                except Exception as e:
                    logger.warning(f"[{trace_id}] Cache write failed, skipping: {e}")

            asyncio.create_task(_write_cache())

        # Add cache metadata to result
        result["cache_hit"] = False
        result["cache_tier"] = None
        result["cache_check_time"] = cache_check_time
        result["service_time"] = service_time

        return result

    @staticmethod
    def _should_cache(result: Dict) -> bool:
        """
        Determine if a response should be cached.

        Skips caching for:
        - Missing or empty responses
        - Tool execution failures
        - Fallback responses that ask user to upload/provide documents
        """
        if not result or "response" not in result:
            return False
        if result.get("tool_error", False):
            return False

        response_lower = result.get("response", "").lower()
        if any(phrase in response_lower for phrase in _FALLBACK_PHRASES):
            return False

        return True

    async def invalidate_session(self, session_id: str) -> bool:
        """Invalidate cache entries for a session (delegates to business invalidation)."""
        if not self.enabled or not self.cache:
            return False
        result = await self.cache.invalidate_business(session_id)
        return bool(result)

    async def invalidate_business(self, business_id: str) -> bool:
        """Invalidate all cache entries for a business across both tiers."""
        if not self.enabled or not self.cache:
            return False
        logger.info(f"Invalidating cache for business {business_id}")
        result = await self.cache.invalidate_business(business_id)
        return bool(result)

    async def get_cache_stats(self) -> Dict:
        """Get tiered cache statistics."""
        if not self.enabled or not self.cache:
            return {"enabled": False}
        return await self.cache.get_stats()
