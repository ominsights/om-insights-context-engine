"""
Cache interceptor for wrapping ContextEngineService with semantic caching.
"""
import time
from typing import Dict, Optional

from shared_layer.logging import StructuredLogger

from context_engine.cache.semantic_cache import SemanticCache
from context_engine.service.context_engine_service import ContextEngineService
from context_engine.models.request import Request

logger = StructuredLogger.get_logger("cache-interceptor")


class CacheInterceptor:
    """
    Interceptor that wraps ContextEngineService with semantic caching.
    
    Checks cache before service invocation and stores results after successful responses.
    Handles cache invalidation on session changes.
    """
    
    def __init__(
        self,
        service: ContextEngineService,
        semantic_cache: SemanticCache
    ):
        """
        Initialize cache interceptor.
        
        Args:
            service: The ContextEngineService to wrap
            semantic_cache: Semantic cache instance
        """
        self.service = service
        self.cache = semantic_cache
        self._last_session_queries: Dict[str, str] = {}
    
    async def process_request(self, request: Request, trace_id: str = None) -> Dict:
        """
        Process request with caching layer.
        
        Args:
            request: The incoming request
            trace_id: Optional trace ID for tracking
            
        Returns:
            Dictionary containing response, response_mode, and optional debug logs
        """
        trace_id = trace_id or "unknown"
        
        # Check cache first
        cache_start = time.time()
        cached_response = await self.cache.get_similar(request.query, request.session_id)
        cache_check_time = time.time() - cache_start
        
        if cached_response:
            logger.info(
                f"[{trace_id}] Cache hit for session {request.session_id} "
                f"(similarity: {cached_response.similarity_score:.4f}, "
                f"check_time: {cache_check_time*1000:.2f}ms)"
            )
            
            return {
                "response": cached_response.response,
                "response_mode": None,
                "debug_logs": [],
                "cache_hit": True,
                "cache_check_time": cache_check_time,
                "similarity_score": cached_response.similarity_score
            }
        
        logger.info(
            f"[{trace_id}] Cache miss for session {request.session_id} "
            f"(check_time: {cache_check_time*1000:.2f}ms)"
        )
        
        # Check if session changed (invalidate cache if needed)
        await self._check_session_change(request)
        
        # Process request through service with LLM fallback
        service_start = time.time()
        try:
            result = self.service.process_request(request, trace_id)
            service_time = time.time() - service_start
        except Exception as e:
            logger.error(
                f"[{trace_id}] Service processing failed: {e}",
                extra={"error_type": type(e).__name__}
            )
            
            # Try to return cached response if available (even if similarity is lower)
            logger.info(f"[{trace_id}] Attempting to find any cached response for fallback")
            
            # Lower the similarity threshold temporarily for fallback
            original_threshold = self.cache.similarity_threshold
            self.cache.similarity_threshold = 0.7  # Lower threshold for fallback
            
            try:
                fallback_response = await self.cache.get_similar(request.query, request.session_id)
                self.cache.similarity_threshold = original_threshold
                
                if fallback_response:
                    logger.warning(
                        f"[{trace_id}] Returning cached response as fallback "
                        f"(similarity: {fallback_response.similarity_score:.4f})",
                        extra={"degraded_mode": True, "component": "llm"}
                    )
                    return {
                        "response": fallback_response.response,
                        "response_mode": None,
                        "debug_logs": [],
                        "cache_hit": True,
                        "fallback": True,
                        "error": str(e)
                    }
            except Exception as cache_error:
                logger.error(f"[{trace_id}] Fallback cache lookup also failed: {cache_error}")
                self.cache.similarity_threshold = original_threshold
            
            # No cached response available, return error
            logger.error(
                f"[{trace_id}] No cached response available for fallback",
                extra={"degraded_mode": True, "component": "llm"}
            )
            return {
                "response": "I apologize, but I'm currently experiencing technical difficulties and cannot process your request. Please try again in a moment.",
                "response_mode": None,
                "debug_logs": [],
                "cache_hit": False,
                "error": str(e),
                "fallback": True
            }
        
        # Store in cache if successful
        if result and "response" in result:
            cache_write_start = time.time()
            success = await self.cache.set_response(
                query=request.query,
                response=result["response"],
                session_id=request.session_id,
                metadata={
                    "business_id": request.business_id,
                    "conversation_id": request.conversation_id,
                    "trace_id": trace_id,
                    "service_time": service_time
                }
            )
            cache_write_time = time.time() - cache_write_start
            
            if success:
                logger.info(
                    f"[{trace_id}] Stored response in cache for session {request.session_id} "
                    f"(write_time: {cache_write_time*1000:.2f}ms)"
                )
            
            # Track last query for session change detection
            self._last_session_queries[request.session_id] = request.query
        
        # Add cache metadata to result
        result["cache_hit"] = False
        result["cache_check_time"] = cache_check_time
        result["service_time"] = service_time
        
        return result
    
    async def _check_session_change(self, request: Request) -> None:
        """
        Check if session has changed and invalidate cache if needed.
        
        Session changes are detected by comparing conversation_id or business_id.
        """
        # For now, we don't invalidate on session changes
        # This could be enhanced to track conversation_id changes
        pass
    
    async def invalidate_session(self, session_id: str) -> bool:
        """
        Manually invalidate all cache entries for a session.
        
        Args:
            session_id: Session identifier
            
        Returns:
            True if invalidated successfully
        """
        success = await self.cache.invalidate(session_id)
        if success and session_id in self._last_session_queries:
            del self._last_session_queries[session_id]
        return success
    
    async def get_cache_stats(self) -> Dict:
        """Get cache statistics."""
        return await self.cache.get_stats()
