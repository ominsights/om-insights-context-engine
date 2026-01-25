"""
Query Cache for Pivot
=====================

Per-user query cache with semantic matching.
This is the fast path - Tier 1 of the intelligent router.

Key Features:
- Per-user isolation (no cross-user sharing)
- Semantic similarity matching (0.90 threshold)
- Quality gate verification before returning cached answers
- 24-hour TTL with invalidation on document upload
- Redis primary with in-memory fallback
"""

import hashlib
import json
import time
import uuid
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List, Tuple
from collections import OrderedDict

import numpy as np
from sentence_transformers import SentenceTransformer
from redis.asyncio import Redis as AsyncRedis

from context_engine.models.pivot.cache import QueryCache
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("query-cache")


class CacheSearchResult:
    """Result of a cache search."""
    
    def __init__(
        self,
        found: bool,
        cache_entry: Optional[QueryCache] = None,
        similarity: float = 0.0,
        search_time_ms: int = 0
    ):
        self.found = found
        self.cache_entry = cache_entry
        self.similarity = similarity
        self.search_time_ms = search_time_ms
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "found": self.found,
            "similarity": self.similarity,
            "search_time_ms": self.search_time_ms,
            "cache_id": self.cache_entry.cache_id if self.cache_entry else None
        }


class PivotQueryCache:
    """
    Query cache for the pivot - per-user cached Q&A pairs.
    
    This is Tier 1 of the intelligent router:
    - Check if we've answered this query before
    - Use semantic similarity (not just exact match)
    - Quality gate verifies relevance before returning
    
    Design Decisions:
    - Per-user: Each user has their own cache (no cross-user sharing)
    - Semantic: 0.90 similarity threshold (lower because quality gate catches false positives)
    - TTL: 24 hours (professional work context changes)
    - Invalidation: Clear on document upload (context changed)
    """
    
    def __init__(
        self,
        redis_client: AsyncRedis,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        similarity_threshold: float = 0.90,
        ttl_hours: int = 24,
        max_entries_per_user: int = 500
    ):
        """
        Initialize the query cache.
        
        Args:
            redis_client: Async Redis client
            embedding_model_name: Sentence transformer model for embeddings
            similarity_threshold: Minimum similarity for cache hit (0.90)
            ttl_hours: Cache TTL in hours (24)
            max_entries_per_user: Max cache entries per user (500)
        """
        self.redis_client = redis_client
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_hours * 3600
        self.max_entries_per_user = max_entries_per_user
        
        # Load embedding model
        logger.info(f"Loading embedding model: {embedding_model_name}")
        self.embedding_model = SentenceTransformer(embedding_model_name)
        
        # Redis key prefixes
        self.cache_prefix = "pivot_query_cache"
        self.user_index_prefix = "pivot_query_cache_idx"
        
        # In-memory fallback
        self._fallback_cache: Dict[str, OrderedDict[str, Tuple[QueryCache, float]]] = {}
        self._redis_available = True
        self._last_health_check = time.time()
        self._health_check_interval = 60
        
        # Stats
        self._hits = 0
        self._misses = 0
    
    def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding vector for text."""
        embedding = self.embedding_model.encode(text, convert_to_numpy=True)
        return embedding.tolist()
    
    def _compute_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """Compute cosine similarity between two embeddings."""
        vec1 = np.array(embedding1)
        vec2 = np.array(embedding2)
        
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        similarity = dot_product / (norm1 * norm2)
        return float(np.clip(similarity, 0.0, 1.0))
    
    def _hash_query(self, query: str) -> str:
        """Generate SHA256 hash for exact match."""
        return hashlib.sha256(query.lower().strip().encode()).hexdigest()
    
    def _cache_key(self, user_id: str, cache_id: str) -> str:
        """Generate Redis key for a cache entry."""
        return f"{self.cache_prefix}:{user_id}:{cache_id}"
    
    def _user_index_key(self, user_id: str) -> str:
        """Generate Redis key for user's cache index."""
        return f"{self.user_index_prefix}:{user_id}"
    
    async def _check_redis_health(self) -> bool:
        """Check if Redis is available."""
        import asyncio
        
        now = time.time()
        if (now - self._last_health_check) < self._health_check_interval:
            return self._redis_available
        
        self._last_health_check = now
        
        try:
            await asyncio.wait_for(self.redis_client.ping(), timeout=1.0)
            if not self._redis_available:
                logger.info("Redis connection restored for query cache")
            self._redis_available = True
            return True
        except Exception as e:
            if self._redis_available:
                logger.warning(f"Redis unavailable for query cache, using fallback: {e}")
            self._redis_available = False
            return False
    
    async def search(
        self,
        user_id: str,
        query_text: str,
        query_embedding: Optional[List[float]] = None
    ) -> CacheSearchResult:
        """
        Search cache for a similar query.
        
        Args:
            user_id: User ID to search within
            query_text: Query text
            query_embedding: Pre-computed embedding (optional)
        
        Returns:
            CacheSearchResult with found status and cache entry
        """
        start_time = time.time()
        
        try:
            # Generate embedding if not provided
            if query_embedding is None:
                query_embedding = self.generate_embedding(query_text)
            
            # Check Redis health
            redis_available = await self._check_redis_health()
            
            if redis_available:
                result = await self._search_redis(user_id, query_text, query_embedding)
            else:
                result = self._search_fallback(user_id, query_text, query_embedding)
            
            result.search_time_ms = int((time.time() - start_time) * 1000)
            
            if result.found:
                self._hits += 1
                logger.info(
                    f"Cache hit for user {user_id}: similarity={result.similarity:.3f}",
                    extra={"user_id": user_id, "similarity": result.similarity}
                )
            else:
                self._misses += 1
            
            return result
            
        except Exception as e:
            logger.error(f"Cache search error: {e}", exc_info=True)
            return CacheSearchResult(
                found=False,
                search_time_ms=int((time.time() - start_time) * 1000)
            )
    
    async def _search_redis(
        self,
        user_id: str,
        query_text: str,
        query_embedding: List[float]
    ) -> CacheSearchResult:
        """Search Redis for similar query."""
        # First try exact match (fast path)
        query_hash = self._hash_query(query_text)
        exact_key = f"{self.cache_prefix}:{user_id}:exact:{query_hash}"
        
        exact_data = await self.redis_client.get(exact_key)
        if exact_data:
            entry = QueryCache.from_mongo_dict(json.loads(exact_data))
            if entry.is_valid():
                return CacheSearchResult(
                    found=True,
                    cache_entry=entry,
                    similarity=1.0
                )
        
        # Semantic search - get all user's cache entries
        user_index_key = self._user_index_key(user_id)
        cache_ids = await self.redis_client.smembers(user_index_key)
        
        if not cache_ids:
            return CacheSearchResult(found=False)
        
        best_similarity = 0.0
        best_entry = None
        
        for cache_id in cache_ids:
            cache_key = self._cache_key(user_id, cache_id.decode() if isinstance(cache_id, bytes) else cache_id)
            data = await self.redis_client.get(cache_key)
            
            if not data:
                continue
            
            entry = QueryCache.from_mongo_dict(json.loads(data))
            
            if not entry.is_valid():
                continue
            
            # Compute similarity
            similarity = self._compute_similarity(query_embedding, entry.query_embedding)
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_entry = entry
        
        # Check threshold
        if best_entry and best_similarity >= self.similarity_threshold:
            return CacheSearchResult(
                found=True,
                cache_entry=best_entry,
                similarity=best_similarity
            )
        
        return CacheSearchResult(found=False, similarity=best_similarity)
    
    def _search_fallback(
        self,
        user_id: str,
        query_text: str,
        query_embedding: List[float]
    ) -> CacheSearchResult:
        """Search in-memory fallback cache."""
        if user_id not in self._fallback_cache:
            return CacheSearchResult(found=False)
        
        user_cache = self._fallback_cache[user_id]
        now = datetime.utcnow().timestamp()
        
        best_similarity = 0.0
        best_entry = None
        
        for cache_id, (entry, expiry) in list(user_cache.items()):
            if now > expiry:
                del user_cache[cache_id]
                continue
            
            if not entry.is_valid():
                continue
            
            similarity = self._compute_similarity(query_embedding, entry.query_embedding)
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_entry = entry
        
        if best_entry and best_similarity >= self.similarity_threshold:
            return CacheSearchResult(
                found=True,
                cache_entry=best_entry,
                similarity=best_similarity
            )
        
        return CacheSearchResult(found=False, similarity=best_similarity)

    async def store(
        self,
        user_id: str,
        query_text: str,
        query_embedding: List[float],
        response_text: str,
        response_sources: List[Dict[str, Any]],
        tools_used: List[str],
        original_query_id: str
    ) -> bool:
        """
        Store a query-response pair in cache.
        
        Called in POST-LLM phase after a successful Tier 3 (full pipeline) response.
        
        Args:
            user_id: User ID
            query_text: Original query
            query_embedding: Query embedding
            response_text: Generated response
            response_sources: Sources used
            tools_used: Tools that generated the response
            original_query_id: Query ID for linking
        
        Returns:
            True if stored successfully
        """
        try:
            cache_id = f"qc_{uuid.uuid4().hex[:12]}"
            query_hash = self._hash_query(query_text)
            
            cache_entry = QueryCache.create_from_query(
                cache_id=cache_id,
                user_id=user_id,
                query_text=query_text,
                query_embedding=query_embedding,
                query_hash=query_hash,
                response_text=response_text,
                response_sources=response_sources,
                tools_used=tools_used,
                original_query_id=original_query_id,
                ttl_hours=self.ttl_seconds // 3600
            )
            
            redis_available = await self._check_redis_health()
            
            if redis_available:
                return await self._store_redis(user_id, cache_entry)
            else:
                return self._store_fallback(user_id, cache_entry)
                
        except Exception as e:
            logger.error(f"Cache store error: {e}", exc_info=True)
            return False
    
    async def _store_redis(self, user_id: str, entry: QueryCache) -> bool:
        """Store cache entry in Redis."""
        try:
            # Check if we need to evict
            await self._evict_if_needed_redis(user_id)
            
            # Store the entry
            cache_key = self._cache_key(user_id, entry.cache_id)
            await self.redis_client.setex(
                cache_key,
                self.ttl_seconds,
                json.dumps(entry.to_mongo_dict(), default=str)
            )
            
            # Store exact match key for fast lookup
            exact_key = f"{self.cache_prefix}:{user_id}:exact:{entry.query_hash}"
            await self.redis_client.setex(
                exact_key,
                self.ttl_seconds,
                json.dumps(entry.to_mongo_dict(), default=str)
            )
            
            # Add to user index
            user_index_key = self._user_index_key(user_id)
            await self.redis_client.sadd(user_index_key, entry.cache_id)
            await self.redis_client.expire(user_index_key, self.ttl_seconds)
            
            logger.info(f"Stored cache entry {entry.cache_id} for user {user_id}")
            return True
            
        except Exception as e:
            logger.error(f"Redis store error: {e}")
            return self._store_fallback(user_id, entry)
    
    def _store_fallback(self, user_id: str, entry: QueryCache) -> bool:
        """Store cache entry in fallback memory."""
        try:
            if user_id not in self._fallback_cache:
                self._fallback_cache[user_id] = OrderedDict()
            
            user_cache = self._fallback_cache[user_id]
            
            # Evict if needed
            if len(user_cache) >= self.max_entries_per_user:
                user_cache.popitem(last=False)
            
            expiry = datetime.utcnow().timestamp() + self.ttl_seconds
            user_cache[entry.cache_id] = (entry, expiry)
            
            logger.info(f"Stored cache entry {entry.cache_id} in fallback for user {user_id}")
            return True
            
        except Exception as e:
            logger.error(f"Fallback store error: {e}")
            return False
    
    async def _evict_if_needed_redis(self, user_id: str) -> None:
        """Evict oldest entries if user cache is full."""
        try:
            user_index_key = self._user_index_key(user_id)
            count = await self.redis_client.scard(user_index_key)
            
            if count >= self.max_entries_per_user:
                # Get all cache IDs and their timestamps
                cache_ids = await self.redis_client.smembers(user_index_key)
                entries_with_time = []
                
                for cache_id in cache_ids:
                    cid = cache_id.decode() if isinstance(cache_id, bytes) else cache_id
                    cache_key = self._cache_key(user_id, cid)
                    data = await self.redis_client.get(cache_key)
                    
                    if data:
                        entry = json.loads(data)
                        created_at = entry.get("created_at", "")
                        entries_with_time.append((cid, created_at))
                
                # Sort by creation time and remove oldest
                entries_with_time.sort(key=lambda x: x[1])
                to_remove = entries_with_time[:len(entries_with_time) - self.max_entries_per_user + 10]
                
                for cache_id, _ in to_remove:
                    cache_key = self._cache_key(user_id, cache_id)
                    await self.redis_client.delete(cache_key)
                    await self.redis_client.srem(user_index_key, cache_id)
                
                logger.info(f"Evicted {len(to_remove)} cache entries for user {user_id}")
                
        except Exception as e:
            logger.error(f"Eviction error: {e}")
    
    async def record_hit(self, user_id: str, cache_id: str) -> None:
        """Record a cache hit (update hit count and last_hit_at)."""
        try:
            redis_available = await self._check_redis_health()
            
            if redis_available:
                cache_key = self._cache_key(user_id, cache_id)
                data = await self.redis_client.get(cache_key)
                
                if data:
                    entry = QueryCache.from_mongo_dict(json.loads(data))
                    entry.record_hit()
                    
                    await self.redis_client.setex(
                        cache_key,
                        self.ttl_seconds,
                        json.dumps(entry.to_mongo_dict(), default=str)
                    )
            else:
                if user_id in self._fallback_cache:
                    if cache_id in self._fallback_cache[user_id]:
                        entry, expiry = self._fallback_cache[user_id][cache_id]
                        entry.record_hit()
                        
        except Exception as e:
            logger.error(f"Record hit error: {e}")
    
    async def invalidate_user_cache(self, user_id: str, reason: str = "document_upload") -> int:
        """
        Invalidate all cache entries for a user.
        
        Called when user uploads new documents (context changed).
        
        Args:
            user_id: User ID
            reason: Reason for invalidation
        
        Returns:
            Number of entries invalidated
        """
        try:
            count = 0
            redis_available = await self._check_redis_health()
            
            if redis_available:
                user_index_key = self._user_index_key(user_id)
                cache_ids = await self.redis_client.smembers(user_index_key)
                
                for cache_id in cache_ids:
                    cid = cache_id.decode() if isinstance(cache_id, bytes) else cache_id
                    cache_key = self._cache_key(user_id, cid)
                    await self.redis_client.delete(cache_key)
                    count += 1
                
                await self.redis_client.delete(user_index_key)
                
                # Also clear exact match keys
                pattern = f"{self.cache_prefix}:{user_id}:exact:*"
                async for key in self.redis_client.scan_iter(match=pattern):
                    await self.redis_client.delete(key)
                    count += 1
            
            # Clear fallback
            if user_id in self._fallback_cache:
                count += len(self._fallback_cache[user_id])
                del self._fallback_cache[user_id]
            
            logger.info(
                f"Invalidated {count} cache entries for user {user_id}",
                extra={"user_id": user_id, "reason": reason, "count": count}
            )
            
            return count
            
        except Exception as e:
            logger.error(f"Cache invalidation error: {e}")
            return 0
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        total = self._hits + self._misses
        hit_rate = self._hits / total if total > 0 else 0.0
        
        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": hit_rate,
            "similarity_threshold": self.similarity_threshold,
            "ttl_hours": self.ttl_seconds // 3600
        }


# Singleton instance
_cache_instance: Optional[PivotQueryCache] = None


def init_query_cache(
    redis_client: AsyncRedis,
    similarity_threshold: float = 0.90,
    ttl_hours: int = 24
) -> PivotQueryCache:
    """Initialize the global query cache."""
    global _cache_instance
    _cache_instance = PivotQueryCache(
        redis_client=redis_client,
        similarity_threshold=similarity_threshold,
        ttl_hours=ttl_hours
    )
    return _cache_instance


def get_query_cache() -> PivotQueryCache:
    """Get the global query cache instance."""
    if _cache_instance is None:
        raise RuntimeError("Query cache not initialized. Call init_query_cache() first.")
    return _cache_instance
