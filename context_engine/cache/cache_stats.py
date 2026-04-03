# context_engine/cache/cache_stats.py
"""
Distributed Cache Statistics — Redis atomic counters.

Works across all workers, survives restarts.
Uses HINCRBY for O(1) atomic increments — no race conditions.
"""

from typing import Dict, Any

from redis.asyncio import Redis as AsyncRedis

from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("cache-stats")


class CacheStats:
    """
    Distributed cache statistics using Redis hash counters.

    Tracks per-tier hits and misses at both global and per-business level.
    All operations are atomic (HINCRBY) and pipeline-batched.
    """

    GLOBAL_KEY = "cache:stats:global"
    SCOPE_PREFIX = "cache:stats:scope"

    def __init__(self, redis_client: AsyncRedis):
        self.redis = redis_client

    async def record_hit(self, tier: str, business_id: str) -> None:
        """
        Record a cache hit for a specific tier.

        Args:
            tier: Cache tier name ("exact" or "semantic")
            business_id: Business that triggered the hit
        """
        try:
            pipe = self.redis.pipeline()
            pipe.hincrby(self.GLOBAL_KEY, f"{tier}_hits", 1)
            pipe.hincrby(f"{self.SCOPE_PREFIX}:{business_id}", f"{tier}_hits", 1)
            await pipe.execute()
        except Exception as e:
            # Stats are best-effort — never block the request
            logger.warning(f"Failed to record cache hit: {e}")

    async def record_miss(self, business_id: str) -> None:
        """
        Record a cache miss.

        Args:
            business_id: Business that triggered the miss
        """
        try:
            pipe = self.redis.pipeline()
            pipe.hincrby(self.GLOBAL_KEY, "misses", 1)
            pipe.hincrby(f"{self.SCOPE_PREFIX}:{business_id}", "misses", 1)
            await pipe.execute()
        except Exception as e:
            logger.warning(f"Failed to record cache miss: {e}")

    async def get_global_stats(self) -> Dict[str, Any]:
        """
        Get global cache statistics.

        Returns:
            Dictionary with hit/miss counts and rates per tier.
        """
        try:
            raw = await self.redis.hgetall(self.GLOBAL_KEY)
            if not raw:
                return self._empty_stats()

            exact_hits = int(raw.get("exact_hits", 0))
            semantic_hits = int(raw.get("semantic_hits", 0))
            misses = int(raw.get("misses", 0))
            total = exact_hits + semantic_hits + misses

            return {
                "exact_hits": exact_hits,
                "semantic_hits": semantic_hits,
                "total_hits": exact_hits + semantic_hits,
                "misses": misses,
                "total_requests": total,
                "hit_rate": (exact_hits + semantic_hits) / total if total > 0 else 0.0,
                "exact_hit_rate": exact_hits / total if total > 0 else 0.0,
                "semantic_hit_rate": semantic_hits / total if total > 0 else 0.0,
            }
        except Exception as e:
            logger.warning(f"Failed to get cache stats: {e}")
            return self._empty_stats()

    async def get_business_stats(self, business_id: str) -> Dict[str, Any]:
        """
        Get cache statistics for a specific business.

        Args:
            business_id: Business identifier

        Returns:
            Dictionary with hit/miss counts for this business.
        """
        try:
            raw = await self.redis.hgetall(f"{self.SCOPE_PREFIX}:{business_id}")
            if not raw:
                return self._empty_stats()

            exact_hits = int(raw.get("exact_hits", 0))
            semantic_hits = int(raw.get("semantic_hits", 0))
            misses = int(raw.get("misses", 0))
            total = exact_hits + semantic_hits + misses

            return {
                "business_id": business_id,
                "exact_hits": exact_hits,
                "semantic_hits": semantic_hits,
                "total_hits": exact_hits + semantic_hits,
                "misses": misses,
                "total_requests": total,
                "hit_rate": (exact_hits + semantic_hits) / total if total > 0 else 0.0,
            }
        except Exception as e:
            logger.warning(f"Failed to get business cache stats: {e}")
            return self._empty_stats()

    async def reset(self) -> bool:
        """Reset all statistics. Useful for testing."""
        try:
            # Delete global stats
            await self.redis.delete(self.GLOBAL_KEY)
            # Delete per-scope stats (scan for pattern)
            keys = []
            async for key in self.redis.scan_iter(match=f"{self.SCOPE_PREFIX}:*", count=500):
                keys.append(key)
            if keys:
                await self.redis.delete(*keys)
            return True
        except Exception as e:
            logger.warning(f"Failed to reset cache stats: {e}")
            return False

    @staticmethod
    def _empty_stats() -> Dict[str, Any]:
        return {
            "exact_hits": 0,
            "semantic_hits": 0,
            "total_hits": 0,
            "misses": 0,
            "total_requests": 0,
            "hit_rate": 0.0,
            "exact_hit_rate": 0.0,
            "semantic_hit_rate": 0.0,
        }
