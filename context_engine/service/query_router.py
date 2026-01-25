"""
Intelligent Query Router
========================

PRE-PRE-LLM layer that routes queries through intelligence tiers.

Tier 1: Query Cache (5ms) - Semantic match to past answers
Tier 2: Memory Synthesis (Phase 2) - Synthesize from past context
Tier 3: Full Pipeline (2-5s) - PRE-LLM/LLM/POST-LLM

Key Features:
- Quality gate for cache hits (LLM verification)
- Per-user cache isolation
- Graceful degradation on failures
- Metrics tracking for optimization
"""

import asyncio
import time
import uuid
from datetime import datetime
from typing import Optional, Dict, Any, Tuple
from enum import Enum

from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import SystemMessage, HumanMessage

from context_engine.cache.query_cache import PivotQueryCache, CacheSearchResult
from context_engine.models.pivot.query import QueryRoute
from context_engine.models.pivot.cache import QueryCache
from shared_layer.logging import StructuredLogger, log_operation

logger = StructuredLogger.get_logger("query-router")


class RouteDecision:
    """Decision from the query router."""
    
    def __init__(
        self,
        route: QueryRoute,
        cached_response: Optional[str] = None,
        cached_sources: Optional[list] = None,
        cache_entry: Optional[QueryCache] = None,
        similarity: float = 0.0,
        quality_score: Optional[float] = None,
        decision_time_ms: int = 0,
        reason: str = ""
    ):
        self.route = route
        self.cached_response = cached_response
        self.cached_sources = cached_sources or []
        self.cache_entry = cache_entry
        self.similarity = similarity
        self.quality_score = quality_score
        self.decision_time_ms = decision_time_ms
        self.reason = reason
    
    @property
    def is_cache_hit(self) -> bool:
        return self.route == QueryRoute.CACHE_HIT
    
    @property
    def is_full_pipeline(self) -> bool:
        return self.route == QueryRoute.FULL_PIPELINE
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "route": self.route.value,
            "similarity": self.similarity,
            "quality_score": self.quality_score,
            "decision_time_ms": self.decision_time_ms,
            "reason": self.reason,
            "cache_id": self.cache_entry.cache_id if self.cache_entry else None
        }


class QueryRouter:
    """
    Intelligent query router - the brain before the brain.
    
    Routes queries through intelligence tiers:
    1. Cache check with quality gate
    2. (Phase 2) Memory synthesis
    3. Full pipeline (existing PRE-LLM/LLM/POST-LLM)
    
    Design Philosophy:
    - Accuracy > Speed for professionals (quality gate)
    - Graceful degradation (cache failure → full pipeline)
    - Per-user isolation (no cross-user cache sharing)
    - Self-improving (cache hit rate increases with usage)
    """
    
    # Quality gate thresholds
    SIMILARITY_SKIP_GATE = 0.99  # Skip quality gate for near-exact matches
    QUALITY_THRESHOLD = 8.0      # Minimum quality score (out of 10)
    
    def __init__(
        self,
        query_cache: PivotQueryCache,
        llm_model: BaseLanguageModel,
        enable_quality_gate: bool = True,
        enable_tier2: bool = False  # Phase 2 feature
    ):
        """
        Initialize the query router.
        
        Args:
            query_cache: Query cache for Tier 1
            llm_model: LLM for quality gate verification
            enable_quality_gate: Whether to verify cache hits with LLM
            enable_tier2: Whether to enable memory synthesis (Phase 2)
        """
        self.query_cache = query_cache
        self.llm_model = llm_model
        self.enable_quality_gate = enable_quality_gate
        self.enable_tier2 = enable_tier2
        
        # Metrics
        self._tier1_hits = 0
        self._tier1_misses = 0
        self._quality_gate_passes = 0
        self._quality_gate_fails = 0
    
    @log_operation(component="QueryRouter")
    async def route(
        self,
        user_id: str,
        query_text: str,
        query_embedding: Optional[list] = None,
        session_id: Optional[str] = None
    ) -> RouteDecision:
        """
        Route a query through intelligence tiers.
        
        Args:
            user_id: User making the query
            query_text: Query text
            query_embedding: Pre-computed embedding (optional)
            session_id: Session ID for context
        
        Returns:
            RouteDecision with route and optional cached response
        """
        start_time = time.time()
        
        try:
            # Generate embedding if not provided
            if query_embedding is None:
                query_embedding = self.query_cache.generate_embedding(query_text)
            
            # ─────────────────────────────────────────────────────────────
            # TIER 1: Query Cache
            # ─────────────────────────────────────────────────────────────
            
            tier1_result = await self._check_tier1(
                user_id=user_id,
                query_text=query_text,
                query_embedding=query_embedding
            )
            
            if tier1_result.is_cache_hit:
                tier1_result.decision_time_ms = int((time.time() - start_time) * 1000)
                return tier1_result
            
            # ─────────────────────────────────────────────────────────────
            # TIER 2: Memory Synthesis (Phase 2 - disabled for MVP)
            # ─────────────────────────────────────────────────────────────
            
            if self.enable_tier2:
                tier2_result = await self._check_tier2(
                    user_id=user_id,
                    query_text=query_text,
                    query_embedding=query_embedding
                )
                
                if tier2_result.route == QueryRoute.MEMORY_HIT:
                    tier2_result.decision_time_ms = int((time.time() - start_time) * 1000)
                    return tier2_result
            
            # ─────────────────────────────────────────────────────────────
            # TIER 3: Full Pipeline
            # ─────────────────────────────────────────────────────────────
            
            decision_time_ms = int((time.time() - start_time) * 1000)
            
            return RouteDecision(
                route=QueryRoute.FULL_PIPELINE,
                similarity=tier1_result.similarity,
                decision_time_ms=decision_time_ms,
                reason="No cache hit, proceeding to full pipeline"
            )
            
        except Exception as e:
            logger.error(f"Router error, defaulting to full pipeline: {e}", exc_info=True)
            
            return RouteDecision(
                route=QueryRoute.FULL_PIPELINE,
                decision_time_ms=int((time.time() - start_time) * 1000),
                reason=f"Router error: {str(e)}"
            )
    
    async def _check_tier1(
        self,
        user_id: str,
        query_text: str,
        query_embedding: list
    ) -> RouteDecision:
        """
        Check Tier 1: Query Cache.
        
        Steps:
        1. Search cache for similar query
        2. If found with high similarity, run quality gate
        3. If quality gate passes, return cached response
        """
        try:
            # Search cache
            search_result = await self.query_cache.search(
                user_id=user_id,
                query_text=query_text,
                query_embedding=query_embedding
            )
            
            if not search_result.found:
                self._tier1_misses += 1
                return RouteDecision(
                    route=QueryRoute.FULL_PIPELINE,
                    similarity=search_result.similarity,
                    reason="No similar query in cache"
                )
            
            cache_entry = search_result.cache_entry
            similarity = search_result.similarity
            
            # ─────────────────────────────────────────────────────────────
            # Quality Gate
            # ─────────────────────────────────────────────────────────────
            
            # Skip quality gate for near-exact matches
            if similarity >= self.SIMILARITY_SKIP_GATE:
                self._tier1_hits += 1
                self._quality_gate_passes += 1
                
                # Record the hit
                await self.query_cache.record_hit(user_id, cache_entry.cache_id)
                
                return RouteDecision(
                    route=QueryRoute.CACHE_HIT,
                    cached_response=cache_entry.response_text,
                    cached_sources=cache_entry.response_sources,
                    cache_entry=cache_entry,
                    similarity=similarity,
                    quality_score=10.0,  # Perfect match
                    reason="Near-exact match, skipped quality gate"
                )
            
            # Run quality gate for semantic matches
            if self.enable_quality_gate:
                quality_score = await self._run_quality_gate(
                    original_query=cache_entry.query_text,
                    new_query=query_text,
                    cached_response=cache_entry.response_text
                )
                
                if quality_score >= self.QUALITY_THRESHOLD:
                    self._tier1_hits += 1
                    self._quality_gate_passes += 1
                    
                    await self.query_cache.record_hit(user_id, cache_entry.cache_id)
                    
                    return RouteDecision(
                        route=QueryRoute.CACHE_HIT,
                        cached_response=cache_entry.response_text,
                        cached_sources=cache_entry.response_sources,
                        cache_entry=cache_entry,
                        similarity=similarity,
                        quality_score=quality_score,
                        reason=f"Quality gate passed: {quality_score}/10"
                    )
                else:
                    self._tier1_misses += 1
                    self._quality_gate_fails += 1
                    
                    return RouteDecision(
                        route=QueryRoute.FULL_PIPELINE,
                        similarity=similarity,
                        quality_score=quality_score,
                        reason=f"Quality gate failed: {quality_score}/10 < {self.QUALITY_THRESHOLD}"
                    )
            else:
                # Quality gate disabled - trust similarity alone
                self._tier1_hits += 1
                
                await self.query_cache.record_hit(user_id, cache_entry.cache_id)
                
                return RouteDecision(
                    route=QueryRoute.CACHE_HIT,
                    cached_response=cache_entry.response_text,
                    cached_sources=cache_entry.response_sources,
                    cache_entry=cache_entry,
                    similarity=similarity,
                    reason="Quality gate disabled, trusting similarity"
                )
                
        except Exception as e:
            logger.error(f"Tier 1 check error: {e}", exc_info=True)
            self._tier1_misses += 1
            
            return RouteDecision(
                route=QueryRoute.FULL_PIPELINE,
                reason=f"Tier 1 error: {str(e)}"
            )

    async def _run_quality_gate(
        self,
        original_query: str,
        new_query: str,
        cached_response: str
    ) -> float:
        """
        Run quality gate to verify cached response relevance.
        
        The Problem:
        - Cached: "What's limitation for property suits?" → "12 years"
        - New: "What's limitation for property suits in commercial disputes?"
        - Similarity: 0.96 (high!) but answer is WRONG
        
        Solution: Ask LLM to verify relevance.
        
        Args:
            original_query: Query that generated the cached response
            new_query: New query being asked
            cached_response: Cached response to verify
        
        Returns:
            Quality score 0-10 (8+ means relevant)
        """
        try:
            prompt = f"""You are a quality verification assistant. Your job is to determine if a cached response is relevant to a new query.

ORIGINAL QUERY (that generated the cached response):
{original_query}

NEW QUERY (being asked now):
{new_query}

CACHED RESPONSE:
{cached_response[:1000]}{"..." if len(cached_response) > 1000 else ""}

TASK: Rate how relevant the cached response is to the NEW query on a scale of 0-10.

Scoring Guide:
- 10: Perfect match, response fully answers the new query
- 8-9: Very relevant, response mostly answers the new query
- 6-7: Somewhat relevant, response partially answers but missing key aspects
- 4-5: Marginally relevant, response touches on the topic but doesn't answer
- 0-3: Not relevant, response doesn't answer the new query

Consider:
1. Are the queries asking about the same thing?
2. Does the cached response actually answer the new query?
3. Are there important differences that make the cached response incorrect?

Respond with ONLY a number from 0 to 10. Nothing else."""

            # Run LLM (light call - just scoring)
            response = await asyncio.to_thread(
                self.llm_model.invoke,
                [SystemMessage(content=prompt)]
            )
            
            # Parse score
            response_text = getattr(response, "content", str(response)).strip()
            
            # Extract number from response
            import re
            numbers = re.findall(r'\d+(?:\.\d+)?', response_text)
            
            if numbers:
                score = float(numbers[0])
                return min(10.0, max(0.0, score))
            
            logger.warning(f"Could not parse quality score from: {response_text}")
            return 5.0  # Default to middle score
            
        except Exception as e:
            logger.error(f"Quality gate error: {e}", exc_info=True)
            return 5.0  # Default to middle score on error
    
    async def _check_tier2(
        self,
        user_id: str,
        query_text: str,
        query_embedding: list
    ) -> RouteDecision:
        """
        Check Tier 2: Memory Synthesis (Phase 2 feature).
        
        This will:
        1. Search user's memory for relevant past queries
        2. If found, synthesize an answer from past context
        3. Use a lighter LLM call than full pipeline
        
        For MVP, this returns FULL_PIPELINE (disabled).
        """
        # Phase 2 implementation
        return RouteDecision(
            route=QueryRoute.FULL_PIPELINE,
            reason="Tier 2 (memory synthesis) not yet implemented"
        )
    
    async def get_metrics(self) -> Dict[str, Any]:
        """Get router metrics."""
        total_tier1 = self._tier1_hits + self._tier1_misses
        tier1_hit_rate = self._tier1_hits / total_tier1 if total_tier1 > 0 else 0.0
        
        total_gate = self._quality_gate_passes + self._quality_gate_fails
        gate_pass_rate = self._quality_gate_passes / total_gate if total_gate > 0 else 0.0
        
        return {
            "tier1_hits": self._tier1_hits,
            "tier1_misses": self._tier1_misses,
            "tier1_hit_rate": tier1_hit_rate,
            "quality_gate_passes": self._quality_gate_passes,
            "quality_gate_fails": self._quality_gate_fails,
            "quality_gate_pass_rate": gate_pass_rate,
            "enable_quality_gate": self.enable_quality_gate,
            "enable_tier2": self.enable_tier2
        }


class RouterEnabledContextEngine:
    """
    Wrapper that adds intelligent routing to the existing Context Engine.
    
    This is the main entry point for the pivot - it wraps the existing
    ContextEngineService and adds the PRE-PRE-LLM routing layer.
    
    Flow:
    1. Query arrives
    2. Router checks tiers (cache → memory → full)
    3. If cache hit: Return immediately
    4. If full pipeline: Call existing ContextEngineService
    5. After full pipeline: Populate cache for future hits
    """
    
    def __init__(
        self,
        context_engine_service,  # Existing ContextEngineService
        query_router: QueryRouter,
        query_cache: PivotQueryCache
    ):
        """
        Initialize the router-enabled context engine.
        
        Args:
            context_engine_service: Existing ContextEngineService
            query_router: Query router for tier decisions
            query_cache: Query cache for storing results
        """
        self.context_engine = context_engine_service
        self.router = query_router
        self.cache = query_cache
    
    @log_operation(component="RouterEnabledContextEngine")
    async def process_request(
        self,
        request,  # Request object
        trace_id: str = None
    ) -> Dict[str, Any]:
        """
        Process a request with intelligent routing.
        
        Args:
            request: Request object with query, user_id, session_id
            trace_id: Optional trace ID
        
        Returns:
            Response dict with response, route info, and debug data
        """
        start_time = time.time()
        
        # Extract user_id from request (pivot uses user_id, not business_id)
        user_id = getattr(request, 'user_id', None) or getattr(request, 'business_id', 'unknown')
        query_text = request.query
        session_id = request.session_id
        
        # Generate embedding once (reused across tiers)
        query_embedding = self.cache.generate_embedding(query_text)
        
        # ─────────────────────────────────────────────────────────────────
        # PRE-PRE-LLM: Route Decision
        # ─────────────────────────────────────────────────────────────────
        
        route_decision = await self.router.route(
            user_id=user_id,
            query_text=query_text,
            query_embedding=query_embedding,
            session_id=session_id
        )
        
        # ─────────────────────────────────────────────────────────────────
        # TIER 1 HIT: Return Cached Response
        # ─────────────────────────────────────────────────────────────────
        
        if route_decision.is_cache_hit:
            total_time_ms = int((time.time() - start_time) * 1000)
            
            logger.info(
                f"Cache hit for user {user_id}: {total_time_ms}ms",
                extra={
                    "user_id": user_id,
                    "route": "cache_hit",
                    "similarity": route_decision.similarity,
                    "quality_score": route_decision.quality_score,
                    "latency_ms": total_time_ms
                }
            )
            
            return {
                "response": route_decision.cached_response,
                "response_mode": "cached",
                "route": route_decision.route.value,
                "route_info": route_decision.to_dict(),
                "sources": route_decision.cached_sources,
                "latency_ms": total_time_ms,
                "debug_logs": [] if not getattr(request, 'debug', False) else [
                    f"Route: {route_decision.route.value}",
                    f"Similarity: {route_decision.similarity:.3f}",
                    f"Quality: {route_decision.quality_score}",
                    f"Reason: {route_decision.reason}"
                ]
            }
        
        # ─────────────────────────────────────────────────────────────────
        # TIER 3: Full Pipeline (existing ContextEngineService)
        # ─────────────────────────────────────────────────────────────────
        
        # Call existing context engine
        result = await self.context_engine.process_request(request, trace_id)
        
        total_time_ms = int((time.time() - start_time) * 1000)
        
        # ─────────────────────────────────────────────────────────────────
        # POST-PIPELINE: Populate Cache
        # ─────────────────────────────────────────────────────────────────
        
        # Store in cache for future hits (fire and forget)
        asyncio.create_task(
            self._populate_cache(
                user_id=user_id,
                query_text=query_text,
                query_embedding=query_embedding,
                response_text=result.get("response", ""),
                response_sources=[],  # TODO: Extract from result
                tools_used=[]  # TODO: Extract from result
            )
        )
        
        # Add route info to result
        result["route"] = route_decision.route.value
        result["route_info"] = route_decision.to_dict()
        result["latency_ms"] = total_time_ms
        
        logger.info(
            f"Full pipeline for user {user_id}: {total_time_ms}ms",
            extra={
                "user_id": user_id,
                "route": "full_pipeline",
                "latency_ms": total_time_ms
            }
        )
        
        return result
    
    async def _populate_cache(
        self,
        user_id: str,
        query_text: str,
        query_embedding: list,
        response_text: str,
        response_sources: list,
        tools_used: list
    ) -> None:
        """Populate cache after full pipeline (background task)."""
        try:
            query_id = f"q_{uuid.uuid4().hex[:12]}"
            
            await self.cache.store(
                user_id=user_id,
                query_text=query_text,
                query_embedding=query_embedding,
                response_text=response_text,
                response_sources=response_sources,
                tools_used=tools_used,
                original_query_id=query_id
            )
            
            logger.debug(f"Populated cache for user {user_id}")
            
        except Exception as e:
            logger.error(f"Cache population error: {e}")
    
    async def invalidate_user_cache(self, user_id: str, reason: str = "document_upload") -> int:
        """
        Invalidate user's cache (called on document upload).
        
        Args:
            user_id: User ID
            reason: Reason for invalidation
        
        Returns:
            Number of entries invalidated
        """
        return await self.cache.invalidate_user_cache(user_id, reason)


# Factory function
def create_router_enabled_engine(
    context_engine_service,
    query_cache: PivotQueryCache,
    llm_model: BaseLanguageModel,
    enable_quality_gate: bool = True
) -> RouterEnabledContextEngine:
    """
    Create a router-enabled context engine.
    
    Args:
        context_engine_service: Existing ContextEngineService
        query_cache: Query cache instance
        llm_model: LLM for quality gate
        enable_quality_gate: Whether to enable quality gate
    
    Returns:
        RouterEnabledContextEngine instance
    """
    router = QueryRouter(
        query_cache=query_cache,
        llm_model=llm_model,
        enable_quality_gate=enable_quality_gate
    )
    
    return RouterEnabledContextEngine(
        context_engine_service=context_engine_service,
        query_router=router,
        query_cache=query_cache
    )
