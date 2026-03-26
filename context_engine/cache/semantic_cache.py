"""
Semantic cache implementation using embedding-based similarity matching.

Design principles:
- Redis is the only storage backend (no in-memory fallback — inconsistent across workers)
- If Redis is down, cache methods return None/False — caller skips cache gracefully
- No mutable shared state on the singleton (thread-safe)
- Eviction uses Redis ZCARD instead of SCAN for O(1) size checks
- Uses OpenAI embeddings (text-embedding-3-small) — no local model to maintain
"""
import hashlib
import json
from typing import Optional, Dict, Any, List
from datetime import datetime
import numpy as np
from openai import AsyncOpenAI
from redis.asyncio import Redis as AsyncRedis

from shared_layer.cache import BaseCache
from context_engine.models.cache_models import (
    CachedResponse,
    SemanticCacheEntry,
    CacheStatisticsSnapshot
)
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("semantic-cache")


class SemanticCache(BaseCache):
    """
    Semantic cache using embedding-based similarity matching.
    Stores query embeddings and responses in Redis with TTL and LRU eviction.
    """

    def __init__(
        self,
        redis_client: AsyncRedis,
        openai_api_key: str,
        embedding_model_name: str = "text-embedding-3-small",
        similarity_threshold: float = 0.92,
        ttl_seconds: int = 600,
        max_entries: int = 10000,
        max_entries_per_scope: int = 50
    ):
        self.redis_client = redis_client
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self.max_entries_per_scope = max_entries_per_scope
        self.embedding_model_name = embedding_model_name

        # Use OpenAI for embeddings — no local model to download/maintain
        self.openai_client = AsyncOpenAI(api_key=openai_api_key)

        # Statistics tracking
        self.stats = CacheStatisticsSnapshot()

        # Redis key prefixes
        self.cache_prefix = "semantic_cache"
        self.lru_key = f"{self.cache_prefix}:lru"
        self.stats_key = f"{self.cache_prefix}:stats"

        logger.info(f"SemanticCache initialized with OpenAI model: {embedding_model_name}")

    async def _generate_embedding(self, text: str) -> List[float]:
        """Generate embedding vector via OpenAI API."""
        response = await self.openai_client.embeddings.create(
            model=self.embedding_model_name,
            input=text
        )
        return response.data[0].embedding

    def _compute_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """Compute cosine similarity between two embeddings (0-1)."""
        vec1 = np.array(embedding1)
        vec2 = np.array(embedding2)

        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        similarity = np.dot(vec1, vec2) / (norm1 * norm2)
        return float(np.clip(similarity, 0.0, 1.0))

    def _compute_cache_key(self, scope_id: str, embedding_hash: str) -> str:
        """Generate Redis cache key."""
        return f"{self.cache_prefix}:{scope_id}:{embedding_hash}"

    def _hash_embedding(self, embedding: List[float]) -> str:
        """Generate short hash from embedding vector."""
        embedding_bytes = json.dumps(embedding, sort_keys=True).encode('utf-8')
        return hashlib.sha256(embedding_bytes).hexdigest()[:16]

    # =========================================================================
    # CORE CACHE OPERATIONS
    # =========================================================================

    async def get_similar(
        self,
        query: str,
        scope_id: str
    ) -> Optional[CachedResponse]:
        """
        Check cache for semantically similar query.

        Args:
            query: Query text
            scope_id: Business ID (scope for cache lookup)

        Returns:
            CachedResponse if similarity > threshold, None otherwise
        """
        # Generate query embedding
        query_embedding = await self._generate_embedding(query)

        # Get all cache entries for this scope
        pattern = f"{self.cache_prefix}:{scope_id}:*"
        keys = []
        async for key in self.redis_client.scan_iter(match=pattern):
            keys.append(key)

        if not keys:
            self.stats.semantic_cache_misses += 1
            return None

        # Find most similar entry
        best_similarity = 0.0
        best_entry = None

        for key in keys:
            data = await self.redis_client.get(key)
            if not data:
                continue

            entry_dict = json.loads(data)
            entry = SemanticCacheEntry(**entry_dict)

            similarity = self._compute_similarity(query_embedding, entry.query_embedding)

            if similarity > best_similarity:
                best_similarity = similarity
                best_entry = entry

        # Check if best match exceeds threshold
        if best_entry and best_similarity >= self.similarity_threshold:
            # Update access count and LRU
            best_entry.access_count += 1
            cache_key = self._compute_cache_key(
                scope_id,
                self._hash_embedding(best_entry.query_embedding)
            )

            # Refresh TTL and update entry
            await self.redis_client.setex(
                cache_key,
                self.ttl_seconds,
                json.dumps(best_entry.model_dump(), default=str)
            )
            await self.redis_client.zadd(
                self.lru_key,
                {cache_key: datetime.utcnow().timestamp()}
            )

            # Update stats
            self.stats.semantic_cache_hits += 1
            total_hits = self.stats.semantic_cache_hits
            self.stats.avg_similarity_score = (
                (self.stats.avg_similarity_score * (total_hits - 1) + best_similarity) / total_hits
            )

            logger.info(f"Cache hit for scope {scope_id} with similarity {best_similarity:.3f}")

            return CachedResponse(
                response=best_entry.response,
                timestamp=best_entry.timestamp,
                similarity_score=best_similarity,
                metadata=best_entry.metadata,
                session_id=scope_id,
                query_text=query
            )

        # No match found
        self.stats.semantic_cache_misses += 1
        return None

    async def set_response(
        self,
        query: str,
        response: str,
        session_id: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Store query embedding and response in cache.

        Args:
            query: Query text
            response: Response text
            session_id: Scope ID (business_id)
            metadata: Optional metadata (includes response_mode, trace_id, etc.)

        Returns:
            True if successful, False otherwise
        """
        # Generate embedding once — reuse in both happy path and error handling
        query_embedding = await self._generate_embedding(query)

        # Evict per-scope if needed (cheap: single SCAN on scope, not global)
        await self._evict_scope_if_needed(session_id)

        embedding_hash = self._hash_embedding(query_embedding)

        # Create cache entry
        entry = SemanticCacheEntry(
            query_embedding=query_embedding,
            query_text=query,
            response=response,
            session_id=session_id,
            timestamp=datetime.utcnow(),
            access_count=0,
            metadata=metadata or {}
        )

        # Store in Redis
        cache_key = self._compute_cache_key(session_id, embedding_hash)
        await self.redis_client.setex(
            cache_key,
            self.ttl_seconds,
            json.dumps(entry.model_dump(), default=str)
        )

        # Update LRU tracking
        await self.redis_client.zadd(
            self.lru_key,
            {cache_key: datetime.utcnow().timestamp()}
        )

        logger.info(f"Stored response in cache for scope {session_id}")
        return True

    # =========================================================================
    # EVICTION
    # =========================================================================

    async def _evict_scope_if_needed(self, scope_id: str) -> None:
        """
        Evict oldest entries for a scope if over per-scope limit.
        Uses a single SCAN on the scope pattern (not global), then pipeline for scores.
        """
        try:
            pattern = f"{self.cache_prefix}:{scope_id}:*"
            scope_keys = []
            async for key in self.redis_client.scan_iter(match=pattern):
                scope_keys.append(key)

            if len(scope_keys) < self.max_entries_per_scope:
                return

            # Pipeline: get all LRU scores in one round-trip
            pipe = self.redis_client.pipeline()
            for key in scope_keys:
                pipe.zscore(self.lru_key, key)
            scores_raw = await pipe.execute()

            scores = [(key, score or 0) for key, score in zip(scope_keys, scores_raw)]
            scores.sort(key=lambda x: x[1])  # oldest first

            # Evict enough to get under limit + 20% buffer
            evict_count = len(scope_keys) - self.max_entries_per_scope + max(1, self.max_entries_per_scope // 5)
            to_evict = [k for k, _ in scores[:evict_count]]

            if to_evict:
                await self.redis_client.delete(*to_evict)
                await self.redis_client.zrem(self.lru_key, *to_evict)
                self.stats.eviction_count += len(to_evict)

                logger.info(f"Evicted {len(to_evict)} entries for scope {scope_id} "
                            f"(was {len(scope_keys)}, limit {self.max_entries_per_scope})")

        except Exception as e:
            logger.error(f"Error during per-scope eviction for {scope_id}: {e}")

    async def _evict_global_if_needed(self) -> None:
        """
        Evict LRU entries if total cache exceeds max_entries.
        Uses ZCARD on the LRU sorted set for O(1) size check instead of SCAN.
        """
        try:
            total = await self.redis_client.zcard(self.lru_key)

            if total < self.max_entries:
                return

            # Evict oldest 10% to avoid frequent eviction
            evict_count = max(1, self.max_entries // 10)
            lru_entries = await self.redis_client.zrange(self.lru_key, 0, evict_count - 1)

            if lru_entries:
                await self.redis_client.delete(*lru_entries)
                await self.redis_client.zrem(self.lru_key, *lru_entries)
                self.stats.eviction_count += len(lru_entries)
                logger.info(f"Global eviction: removed {len(lru_entries)} entries (total was {total})")

        except Exception as e:
            logger.error(f"Error during global cache eviction: {e}")

    # =========================================================================
    # BASE CACHE INTERFACE (required by BaseCache ABC)
    # =========================================================================

    async def get(self, key: str) -> Optional[Any]:
        """Retrieve a value from cache by key."""
        try:
            data = await self.redis_client.get(key)
            if data:
                return json.loads(data)
            return None
        except Exception as e:
            logger.error(f"Error getting cache key {key}: {e}")
            return None

    async def set(
        self,
        key: str,
        value: Any,
        ttl: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """Store a value in cache with optional TTL."""
        try:
            ttl = ttl or self.ttl_seconds
            await self.redis_client.setex(key, ttl, json.dumps(value, default=str))
            return True
        except Exception as e:
            logger.error(f"Error setting cache key {key}: {e}")
            return False

    async def delete(self, key: str) -> bool:
        """Delete a value from cache."""
        try:
            result = await self.redis_client.delete(key)
            await self.redis_client.zrem(self.lru_key, key)
            return result > 0
        except Exception as e:
            logger.error(f"Error deleting cache key {key}: {e}")
            return False

    async def invalidate(self, scope_id: str) -> bool:
        """Invalidate all cache entries for a scope (business)."""
        try:
            pattern = f"{self.cache_prefix}:{scope_id}:*"
            keys = []
            async for key in self.redis_client.scan_iter(match=pattern):
                keys.append(key)

            if keys:
                await self.redis_client.delete(*keys)
                await self.redis_client.zrem(self.lru_key, *keys)
                logger.info(f"Invalidated {len(keys)} cache entries for scope {scope_id}")

            return True
        except Exception as e:
            logger.error(f"Error invalidating cache for scope {scope_id}: {e}")
            return False

    async def exists(self, key: str) -> bool:
        """Check if a key exists in cache."""
        try:
            return await self.redis_client.exists(key) > 0
        except Exception as e:
            logger.error(f"Error checking cache key {key}: {e}")
            return False

    async def clear(self) -> bool:
        """Clear all entries from cache."""
        try:
            pattern = f"{self.cache_prefix}:*"
            keys = []
            async for key in self.redis_client.scan_iter(match=pattern):
                keys.append(key)

            if keys:
                await self.redis_client.delete(*keys)

            await self.redis_client.delete(self.lru_key)
            await self.redis_client.delete(self.stats_key)

            self.stats = CacheStatisticsSnapshot()
            logger.info("Cleared semantic cache")
            return True
        except Exception as e:
            logger.error(f"Error clearing cache: {e}")
            return False

    async def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics using ZCARD for O(1) size check."""
        try:
            current_size = await self.redis_client.zcard(self.lru_key)

            return {
                "semantic_cache_hits": self.stats.semantic_cache_hits,
                "semantic_cache_misses": self.stats.semantic_cache_misses,
                "hit_rate": self.stats.semantic_hit_rate,
                "avg_similarity_score": self.stats.avg_similarity_score,
                "eviction_count": self.stats.eviction_count,
                "current_size": current_size,
                "max_size": self.max_entries,
                "max_per_scope": self.max_entries_per_scope,
                "ttl_seconds": self.ttl_seconds,
                "similarity_threshold": self.similarity_threshold,
                "timestamp": self.stats.timestamp.isoformat()
            }
        except Exception as e:
            logger.error(f"Error getting cache stats: {e}")
            return {}
