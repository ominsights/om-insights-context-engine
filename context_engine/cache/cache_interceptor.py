"""
Cache interceptor for wrapping ContextEngineService with semantic caching.

Design principles:
- Cache is a performance optimization, not a reliability layer
- On cache failure: skip cache, hit LLM (never return stale/approximate answers)
- No mutable shared state (thread-safe under concurrent requests)
- Professionals make legal/financial decisions — wrong answers are worse than slow answers
- When disabled, acts as a transparent passthrough with zero overhead
"""
import time
from typing import Dict, Optional

from context_engine.cache.semantic_cache import SemanticCache
from context_engine.models.request import Request
from context_engine.service.context_engine_service import ContextEngineService
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("cache-interceptor")


class CacheInterceptor:
    """
    Interceptor that wraps ContextEngineService with semantic caching.

    Checks cache before service invocation and stores results after successful responses.
    On any cache error, falls through to the real service — never returns degraded answers.

    When `enabled=False`, acts as a zero-overhead passthrough — no embedding calls,
    no Redis scans, no cache writes. The service is called directly.
    """

    def __init__(self, service: ContextEngineService, semantic_cache: Optional[SemanticCache] = None,
                 enabled: bool = True):
        self.service = service
        self.cache = semantic_cache
        self.enabled = enabled and semantic_cache is not None

        if not self.enabled:
            logger.info("Semantic cache DISABLED — passthrough mode (zero overhead)")
        else:
            logger.info("Semantic cache enabled")

    async def process_request(self, request: Request, trace_id: str = None) -> Dict:
        """Process request, bypassing cache entirely when disabled."""
        trace_id = trace_id or "unknown"

        # --- PASSTHROUGH MODE (cache disabled) ---
        if not self.enabled:
            service_start = time.time()
            result = await self.service.process_request(request, trace_id)
            service_time = time.time() - service_start
            result["cache_hit"] = False
            result["cache_check_time"] = 0.0
            result["service_time"] = service_time
            return result

        # --- CACHE-ENABLED MODE ---
        # Scope by business_id so cache persists across sessions
        cache_scope = request.business_id
        cache_check_time = 0.0

        # --- CACHE READ ---
        try:
            cache_start = time.time()
            cached_response = await self.cache.get_similar(request.query, cache_scope)
            cache_check_time = time.time() - cache_start

            if cached_response:
                logger.info(f"[{trace_id}] Cache hit for business {request.business_id} "
                            f"(similarity: {cached_response.similarity_score:.4f}, "
                            f"check_time: {cache_check_time * 1000:.2f}ms)")

                return {
                    "response": cached_response.response,
                    "response_mode": cached_response.metadata.get("response_mode"),
                    "debug_logs": [],
                    "cache_hit": True,
                    "cache_check_time": cache_check_time,
                    "similarity_score": cached_response.similarity_score
                }

            logger.info(f"[{trace_id}] Cache miss for business {request.business_id} "
                        f"(check_time: {cache_check_time * 1000:.2f}ms)")

        except Exception as e:
            # Cache read failed — log and continue to service (cache is optional)
            logger.warning(f"[{trace_id}] Cache read failed, skipping: {e}")

        # --- SERVICE CALL ---
        # Let exceptions propagate — the API layer handles error responses
        service_start = time.time()
        result = await self.service.process_request(request, trace_id)
        service_time = time.time() - service_start

        # --- CACHE WRITE (best-effort, never blocks response) ---
        # Only cache responses where tools executed successfully.
        # Don't cache fallback/error responses — they'd poison the cache.
        tool_failed = result.get("tool_error", False)
        response_text = result.get("response", "")
        # Heuristic: if the response asks user to upload/provide documents, it's a tool failure fallback
        is_fallback_response = any(phrase in response_text.lower() for phrase in [
            "please upload", "please ensure that the documents", "please provide",
            "i will need to review", "could not find a relevant document",
            "unable to access", "i need to analyze the specific document",
        ])

        if result and "response" in result and not tool_failed and not is_fallback_response:
            try:
                cache_write_start = time.time()
                await self.cache.set_response(
                    query=request.query,
                    response=result["response"],
                    session_id=cache_scope,
                    metadata={
                        "business_id": request.business_id,
                        "session_id": request.session_id,
                        "conversation_id": request.conversation_id,
                        "response_mode": result.get("response_mode"),
                        "trace_id": trace_id,
                        "service_time": service_time
                    }
                )
                cache_write_time = time.time() - cache_write_start
                logger.info(f"[{trace_id}] Cached response for business {request.business_id} "
                            f"(write_time: {cache_write_time * 1000:.2f}ms)")
            except Exception as e:
                # Cache write failed — log and move on (response already computed)
                logger.warning(f"[{trace_id}] Cache write failed, skipping: {e}")

        # Add cache metadata to result
        result["cache_hit"] = False
        result["cache_check_time"] = cache_check_time
        result["service_time"] = service_time

        return result

    async def invalidate_session(self, session_id: str) -> bool:
        """Manually invalidate all cache entries for a session."""
        if not self.enabled or not self.cache:
            return False
        return await self.cache.invalidate(session_id)

    async def invalidate_business(self, business_id: str) -> bool:
        """
        Invalidate all cache entries for a business.
        Call after document upload/deletion so stale cached answers don't persist.
        """
        if not self.enabled or not self.cache:
            return False
        logger.info(f"Invalidating cache for business {business_id}")
        return await self.cache.invalidate(business_id)

    async def get_cache_stats(self) -> Dict:
        """Get cache statistics."""
        if not self.enabled or not self.cache:
            return {"enabled": False}
        return await self.cache.get_stats()
