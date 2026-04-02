# context_engine/cache/exact_match_cache.py
"""
Tier 1: Exact Match Cache — sub-millisecond deterministic lookup.

Normalized query + scope → SHA256 → single Redis GET.
No embeddings, no similarity math, no external API calls.

This handles the most common case: user asks the exact same question
(or trivially different — extra spaces, trailing punctuation, case).
Expected hit rate: 30-40% of all requests.
"""

import hashlib
import json
import re
from typing import Optional, Dict, Any

from redis.asyncio import Redis as AsyncRedis

from context_engine.cache.cache_scope import CacheScope
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("exact-match-cache")


class ExactMatchCache:
    """
    Deterministic hash-based exact match cache.

    Key structure: cache:exact:{scope_key}:{query_hash}
    Value: JSON-serialized response dict
    """

    PREFIX = "cache:exact"

    def __init__(self, redis_client: AsyncRedis, default_ttl: int = 600):
        """
        Initialize exact match cache.

        Args:
            redis_client: Async Redis client
            default_ttl: Default TTL in seconds (default: 600 = 10 minutes)
        """
        self.redis = redis_client
        self.default_ttl = default_ttl

    @staticmethod
    def _normalize(query: str) -> str:
        """
        Normalize query for deterministic matching.

        Handles: case, whitespace, trailing punctuation.
        "What are GST deadlines?" == "what are gst deadlines" == "  What are GST deadlines?? "
        """
        q = query.lower().strip()
        q = re.sub(r"\s+", " ", q)
        q = q.rstrip("?.!,;:")
        return q

    def _build_key(self, query: str, scope: CacheScope) -> str:
        """Build deterministic Redis key from normalized query + scope."""
        normalized = self._normalize(query)
        query_hash = hashlib.sha256(normalized.encode()).hexdigest()[:16]
        return f"{self.PREFIX}:{scope.scope_key}:{query_hash}"

    async def get(self, query: str, scope: CacheScope) -> Optional[Dict[str, Any]]:
        """
        Look up exact match.

        Args:
            query: User query text
            scope: Cache scope (business + tools + docs + domain)

        Returns:
            Cached response dict if found, None otherwise
        """
        try:
            key = self._build_key(query, scope)
            data = await self.redis.get(key)
            if data:
                return json.loads(data)
            return None
        except Exception as e:
            logger.warning(f"Exact cache read failed: {e}")
            return None

    async def set(
        self,
        query: str,
        scope: CacheScope,
        response_data: Dict[str, Any],
        ttl: Optional[int] = None,
    ) -> bool:
        """
        Store exact match entry.

        Args:
            query: User query text
            scope: Cache scope
            response_data: Response dict to cache (must contain "response" key)
            ttl: Optional TTL override

        Returns:
            True if stored successfully
        """
        try:
            key = self._build_key(query, scope)
            await self.redis.setex(
                key,
                ttl or self.default_ttl,
                json.dumps(response_data, default=str),
            )
            return True
        except Exception as e:
            logger.warning(f"Exact cache write failed: {e}")
            return False

    async def invalidate_business(self, business_id: str) -> int:
        """
        Delete all exact-match entries for a business.

        Uses SCAN with count hint for batched iteration.

        Args:
            business_id: Business identifier

        Returns:
            Number of keys deleted
        """
        try:
            pattern = f"{self.PREFIX}:{business_id}:*"
            keys = []
            async for key in self.redis.scan_iter(match=pattern, count=500):
                keys.append(key)
            if keys:
                await self.redis.delete(*keys)
                logger.info(
                    f"Invalidated {len(keys)} exact-match entries for business {business_id}"
                )
            return len(keys)
        except Exception as e:
            logger.warning(f"Exact cache invalidation failed: {e}")
            return 0

    async def clear(self) -> bool:
        """Clear all exact-match cache entries."""
        try:
            keys = []
            async for key in self.redis.scan_iter(match=f"{self.PREFIX}:*", count=500):
                keys.append(key)
            if keys:
                await self.redis.delete(*keys)
            return True
        except Exception as e:
            logger.warning(f"Exact cache clear failed: {e}")
            return False
