# context_engine/cache/tiered_cache.py
"""
Tiered Cache Orchestrator — Tier 1 (exact) → Tier 2 (semantic) → miss.

Single entry point for CacheInterceptor. Coordinates both tiers,
handles promotion (semantic hit → exact write), and delegates
invalidation to both tiers.

Design:
- If Tier 2 is unavailable (Redis doesn't support vector search),
  only Tier 1 runs. Still a massive win over no cache.
- All operations are best-effort — failures never block the request.
- Stats are recorded via distributed Redis counters.
"""

import time
from typing import Optional, Dict, Any

from context_engine.cache.cache_scope import CacheScope
from context_engine.cache.cache_stats import CacheStats
from context_engine.cache.exact_match_cache import ExactMatchCache
from context_engine.cache.semantic_cache_v2 import SemanticCacheV2
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("tiered-cache")


class TieredCache:
    """
    Orchestrates 2-tier cache lookup and write-through.

    Tier 1: Exact match — deterministic hash, < 1ms
    Tier 2: Semantic match — HNSW vector search, < 10ms

    On Tier 2 hit, the result is promoted to Tier 1 so subsequent
    identical queries get the faster exact-match path.
    """

    def __init__(
        self,
        exact_cache: ExactMatchCache,
        semantic_cache: SemanticCacheV2,
        stats: CacheStats,
        enabled: bool = True,
        tier2_enabled: bool = False,
    ):
        """
        Initialize tiered cache.

        Args:
            exact_cache: Tier 1 exact match cache
            semantic_cache: Tier 2 semantic similarity cache
            stats: Distributed statistics tracker
            enabled: Master switch — controls Tier 1 (default: True)
            tier2_enabled: Feature flag for Tier 2 semantic search (default: False)
        """
        self.exact = exact_cache
        self.semantic = semantic_cache
        self.stats = stats
        self.enabled = enabled
        self.tier2_enabled = tier2_enabled

    async def get(
        self, query: str, scope: CacheScope
    ) -> Optional[Dict[str, Any]]:
        """
        Look up query in Tier 1, then Tier 2.

        Args:
            query: User query text
            scope: Cache scope (business + tools + docs + domain)

        Returns:
            Cached response dict with cache_tier indicator, or None
        """
        if not self.enabled:
            return None

        start = time.time()

        # ── Tier 1: Exact Match ──────────────────────────────────
        result = await self.exact.get(query, scope)
        if result:
            result["cache_tier"] = "exact"
            elapsed_ms = (time.time() - start) * 1000
            await self.stats.record_hit("exact", scope.business_id)
            logger.info(
                f"Tier 1 (exact) cache hit for {scope.business_id} "
                f"({elapsed_ms:.1f}ms)"
            )
            return result

        # ── Tier 2: Semantic Match ───────────────────────────────
        if self.tier2_enabled:
            result = await self.semantic.get_similar(query, scope)
            if result:
                result["cache_tier"] = "semantic"
                elapsed_ms = (time.time() - start) * 1000
                await self.stats.record_hit("semantic", scope.business_id)

                # Promote to Tier 1 for future exact matches of this query
                await self.exact.set(query, scope, {
                    "response": result.get("response", ""),
                    "response_mode": result.get("response_mode"),
                })

                logger.info(
                    f"Tier 2 (semantic) cache hit for {scope.business_id} "
                    f"(similarity={result.get('similarity_score', 0):.3f}, "
                    f"{elapsed_ms:.1f}ms, promoted to Tier 1)"
                )
                return result

        # ── Miss ─────────────────────────────────────────────────
        elapsed_ms = (time.time() - start) * 1000
        await self.stats.record_miss(scope.business_id)
        logger.debug(
            f"Cache miss for {scope.business_id} ({elapsed_ms:.1f}ms)"
        )
        return None

    async def set(
        self,
        query: str,
        scope: CacheScope,
        response: str,
        response_mode: str = None,
        metadata: Optional[Dict[str, Any]] = None,
        ttl: Optional[int] = None,
    ) -> None:
        """
        Write response to both tiers.

        Args:
            query: User query text
            scope: Cache scope
            response: LLM response text
            response_mode: Response format mode
            metadata: Optional metadata
            ttl: Optional TTL override
        """
        if not self.enabled:
            return

        # Write to Tier 1 (exact)
        cache_data = {
            "response": response,
            "response_mode": response_mode,
        }
        await self.exact.set(query, scope, cache_data, ttl=ttl)

        # Write to Tier 2 (semantic) — only if feature flag is on
        if self.tier2_enabled:
            await self.semantic.set_response(
                query, scope, response, response_mode, metadata, ttl=ttl
            )

    async def invalidate_business(self, business_id: str) -> Dict[str, int]:
        """
        Invalidate all cache entries for a business across both tiers.

        Args:
            business_id: Business identifier

        Returns:
            Dict with count of deleted entries per tier
        """
        exact_count = await self.exact.invalidate_business(business_id)
        semantic_count = await self.semantic.invalidate_business(business_id)
        logger.info(
            f"Invalidated cache for business {business_id}: "
            f"exact={exact_count}, semantic={semantic_count}"
        )
        return {"exact": exact_count, "semantic": semantic_count}

    async def get_stats(self) -> Dict[str, Any]:
        """Get combined cache statistics."""
        stats = await self.stats.get_global_stats()
        stats["enabled"] = self.enabled
        stats["tier2_enabled"] = self.tier2_enabled
        stats["tier2_available"] = self.tier2_enabled and self.semantic.is_available
        return stats

    async def clear(self) -> bool:
        """Clear all entries from both tiers."""
        t1 = await self.exact.clear()
        t2 = await self.semantic.clear()
        await self.stats.reset()
        return t1 and t2
