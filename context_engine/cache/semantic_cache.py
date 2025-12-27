"""
Semantic cache implementation using embedding-based similarity matching.
"""
import hashlib
import json
from typing import Optional, Dict, Any, List
from datetime import datetime, timedelta
import numpy as np
from sentence_transformers import SentenceTransformer
from redis import Redis
from redis.asyncio import Redis as AsyncRedis
from collections import OrderedDict
import asyncio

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
    Stores query embeddings and responses with TTL and LRU eviction.
    """
    
    def __init__(
        self,
        redis_client: AsyncRedis,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        similarity_threshold: float = 0.92,
        ttl_seconds: int = 3600,
        max_entries: int = 10000
    ):
        """
        Initialize semantic cache.
        
        Args:
            redis_client: Async Redis client for storage
            embedding_model_name: Name of sentence-transformers model
            similarity_threshold: Minimum similarity score for cache hit (0-1)
            ttl_seconds: Time-to-live for cache entries in seconds
            max_entries: Maximum number of entries before LRU eviction
        """
        self.redis_client = redis_client
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        
        # Load embedding model
        logger.info(f"Loading embedding model: {embedding_model_name}")
        self.embedding_model = SentenceTransformer(embedding_model_name)
        
        # Statistics tracking
        self.stats = CacheStatisticsSnapshot()
        
        # Redis key prefixes
        self.cache_prefix = "semantic_cache"
        self.lru_key = f"{self.cache_prefix}:lru"
        self.stats_key = f"{self.cache_prefix}:stats"
        
        # In-memory fallback storage
        self._fallback_cache: OrderedDict[str, tuple[SemanticCacheEntry, float]] = OrderedDict()
        self._redis_available = True
        import time
        self._last_health_check = time.time()
        self._health_check_interval = 60  # Check every 60 seconds
    
    def _generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding vector for text.
        
        Args:
            text: Input text
            
        Returns:
            Embedding vector as list of floats
        """
        embedding = self.embedding_model.encode(text, convert_to_numpy=True)
        return embedding.tolist()
    
    def _compute_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            Cosine similarity score (0-1)
        """
        vec1 = np.array(embedding1)
        vec2 = np.array(embedding2)
        
        # Cosine similarity
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        similarity = dot_product / (norm1 * norm2)
        # Clamp to [0, 1] to handle floating point precision issues
        return float(np.clip(similarity, 0.0, 1.0))
    
    def _compute_cache_key(self, session_id: str, embedding_hash: str) -> str:
        """
        Generate cache key from session ID and embedding hash.
        
        Args:
            session_id: Session identifier
            embedding_hash: Hash of query embedding
            
        Returns:
            Redis cache key
        """
        return f"{self.cache_prefix}:{session_id}:{embedding_hash}"
    
    def _hash_embedding(self, embedding: List[float]) -> str:
        """
        Generate hash from embedding vector.
        
        Args:
            embedding: Embedding vector
            
        Returns:
            Hash string
        """
        # Convert to bytes and hash
        embedding_bytes = json.dumps(embedding, sort_keys=True).encode('utf-8')
        return hashlib.sha256(embedding_bytes).hexdigest()[:16]
    
    async def _check_redis_health(self) -> bool:
        """
        Check if Redis is available and healthy.
        
        Returns:
            True if Redis is available, False otherwise
        """
        # Only check periodically to avoid overhead
        import time
        now = time.time()
        if (now - self._last_health_check) < self._health_check_interval:
            return self._redis_available
        
        self._last_health_check = now
        
        try:
            # Simple ping to check connectivity
            await asyncio.wait_for(self.redis_client.ping(), timeout=1.0)
            if not self._redis_available:
                logger.info("Redis connection restored, switching from fallback mode")
            self._redis_available = True
            return True
        except Exception as e:
            if self._redis_available:
                logger.warning(f"Redis unavailable, switching to in-memory fallback: {e}")
            self._redis_available = False
            return False
    
    def _fallback_get_similar(
        self,
        query_embedding: List[float],
        session_id: str
    ) -> Optional[CachedResponse]:
        """
        Get similar query from in-memory fallback cache.
        
        Args:
            query_embedding: Query embedding vector
            session_id: Session identifier
            
        Returns:
            Cached response if similarity > threshold, None otherwise
        """
        best_similarity = 0.0
        best_entry = None
        best_key = None
        
        # Search through fallback cache
        for key, (entry, expiry) in list(self._fallback_cache.items()):
            # Check if entry is expired
            if datetime.utcnow().timestamp() > expiry:
                del self._fallback_cache[key]
                continue
            
            # Check if entry matches session
            if entry.session_id != session_id:
                continue
            
            # Compute similarity
            similarity = self._compute_similarity(query_embedding, entry.query_embedding)
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_entry = entry
                best_key = key
        
        # Check if best match exceeds threshold
        if best_entry and best_similarity >= self.similarity_threshold:
            # Update access count and move to end (LRU)
            best_entry.access_count += 1
            self._fallback_cache.move_to_end(best_key)
            
            return CachedResponse(
                response=best_entry.response,
                timestamp=best_entry.timestamp,
                similarity_score=best_similarity,
                metadata=best_entry.metadata,
                session_id=session_id,
                query_text=best_entry.query_text
            )
        
        return None
    
    def _fallback_set_response(
        self,
        query_embedding: List[float],
        query: str,
        response: str,
        session_id: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Store response in in-memory fallback cache.
        
        Args:
            query_embedding: Query embedding vector
            query: Query text
            response: Response text
            session_id: Session identifier
            metadata: Optional metadata
            
        Returns:
            True if successful
        """
        try:
            # Evict if at capacity
            if len(self._fallback_cache) >= self.max_entries:
                # Remove oldest entry (first item in OrderedDict)
                self._fallback_cache.popitem(last=False)
                self.stats.eviction_count += 1
            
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
            
            # Compute expiry time
            expiry = datetime.utcnow().timestamp() + self.ttl_seconds
            
            # Store in fallback cache
            embedding_hash = self._hash_embedding(query_embedding)
            cache_key = f"{session_id}:{embedding_hash}"
            self._fallback_cache[cache_key] = (entry, expiry)
            
            return True
        except Exception as e:
            logger.error(f"Error storing in fallback cache: {e}")
            return False
    
    async def get(self, key: str) -> Optional[Any]:
        """
        Retrieve a value from cache by key.
        This is a simplified interface - use get_similar() for semantic search.
        
        Args:
            key: Cache key
            
        Returns:
            Cached value if found, None otherwise
        """
        try:
            data = await self.redis_client.get(key)
            if data:
                return json.loads(data)
            return None
        except Exception as e:
            logger.error(f"Error getting cache key {key}: {e}")
            return None
    
    async def get_similar(
        self,
        query: str,
        session_id: str
    ) -> Optional[CachedResponse]:
        """
        Check cache for semantically similar query.
        
        Args:
            query: Query text
            session_id: Session identifier
            
        Returns:
            Cached response if similarity > threshold, None otherwise
        """
        try:
            # Generate query embedding
            query_embedding = self._generate_embedding(query)
            
            # Check Redis health and use fallback if needed
            redis_available = await self._check_redis_health()
            
            if not redis_available:
                # Use in-memory fallback
                result = self._fallback_get_similar(query_embedding, session_id)
                if result:
                    self.stats.semantic_cache_hits += 1
                    logger.info(f"Fallback cache hit for session {session_id}")
                else:
                    self.stats.semantic_cache_misses += 1
                return result
            
            # Get all cache entries for this session
            pattern = f"{self.cache_prefix}:{session_id}:*"
            keys = []
            async for key in self.redis_client.scan_iter(match=pattern):
                keys.append(key)
            
            if not keys:
                self.stats.semantic_cache_misses += 1
                await self._update_stats()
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
                
                # Compute similarity
                similarity = self._compute_similarity(
                    query_embedding,
                    entry.query_embedding
                )
                
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_entry = entry
            
            # Check if best match exceeds threshold
            if best_entry and best_similarity >= self.similarity_threshold:
                # Update access count and LRU
                best_entry.access_count += 1
                cache_key = self._compute_cache_key(
                    session_id,
                    self._hash_embedding(best_entry.query_embedding)
                )
                
                # Update entry in Redis
                await self.redis_client.setex(
                    cache_key,
                    self.ttl_seconds,
                    json.dumps(best_entry.model_dump(), default=str)
                )
                
                # Update LRU
                await self.redis_client.zadd(
                    self.lru_key,
                    {cache_key: datetime.utcnow().timestamp()}
                )
                
                # Update stats
                self.stats.semantic_cache_hits += 1
                self.stats.avg_similarity_score = (
                    (self.stats.avg_similarity_score * (self.stats.semantic_cache_hits - 1) + best_similarity)
                    / self.stats.semantic_cache_hits
                )
                await self._update_stats()
                
                logger.info(
                    f"Cache hit for session {session_id} with similarity {best_similarity:.3f}"
                )
                
                return CachedResponse(
                    response=best_entry.response,
                    timestamp=best_entry.timestamp,
                    similarity_score=best_similarity,
                    metadata=best_entry.metadata,
                    session_id=session_id,
                    query_text=query
                )
            
            # No match found
            self.stats.semantic_cache_misses += 1
            await self._update_stats()
            return None
            
        except Exception as e:
            logger.error(f"Error in semantic cache lookup: {e}")
            self.stats.semantic_cache_misses += 1
            
            # Try fallback on error
            try:
                result = self._fallback_get_similar(query_embedding, session_id)
                if result:
                    logger.info(f"Fallback cache hit after Redis error for session {session_id}")
                    self.stats.semantic_cache_hits += 1
                    return result
            except Exception as fallback_error:
                logger.error(f"Fallback cache also failed: {fallback_error}")
            
            return None
    
    async def set(
        self,
        key: str,
        value: Any,
        ttl: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Store a value in cache with optional TTL.
        This is a simplified interface - use set_response() for semantic caching.
        
        Args:
            key: Cache key
            value: Value to cache
            ttl: Time-to-live in seconds
            metadata: Optional metadata
            
        Returns:
            True if successful, False otherwise
        """
        try:
            ttl = ttl or self.ttl_seconds
            await self.redis_client.setex(
                key,
                ttl,
                json.dumps(value, default=str)
            )
            return True
        except Exception as e:
            logger.error(f"Error setting cache key {key}: {e}")
            return False
    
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
            session_id: Session identifier
            metadata: Optional metadata
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Generate embedding
            query_embedding = self._generate_embedding(query)
            
            # Check Redis health and use fallback if needed
            redis_available = await self._check_redis_health()
            
            if not redis_available:
                # Use in-memory fallback
                success = self._fallback_set_response(
                    query_embedding, query, response, session_id, metadata
                )
                if success:
                    logger.info(f"Stored response in fallback cache for session {session_id}")
                return success
            
            # Check if we need to evict entries
            await self._evict_if_needed()
            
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
            
            # Update LRU
            await self.redis_client.zadd(
                self.lru_key,
                {cache_key: datetime.utcnow().timestamp()}
            )
            
            logger.info(f"Stored response in semantic cache for session {session_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error storing in semantic cache: {e}")
            
            # Try fallback on error
            try:
                query_embedding = self._generate_embedding(query)
                success = self._fallback_set_response(
                    query_embedding, query, response, session_id, metadata
                )
                if success:
                    logger.info(f"Stored response in fallback cache after Redis error for session {session_id}")
                return success
            except Exception as fallback_error:
                logger.error(f"Fallback cache also failed: {fallback_error}")
            
            return False
    
    async def _evict_if_needed(self) -> None:
        """Evict least recently used entries if cache is full."""
        try:
            # Count current entries
            pattern = f"{self.cache_prefix}:*:*"
            count = 0
            async for _ in self.redis_client.scan_iter(match=pattern):
                count += 1
            
            if count >= self.max_entries:
                # Get least recently used entries
                lru_entries = await self.redis_client.zrange(
                    self.lru_key,
                    0,
                    count - self.max_entries + 100  # Evict extra to avoid frequent evictions
                )
                
                # Delete entries
                if lru_entries:
                    await self.redis_client.delete(*lru_entries)
                    await self.redis_client.zrem(self.lru_key, *lru_entries)
                    
                    self.stats.eviction_count += len(lru_entries)
                    await self._update_stats()
                    
                    logger.info(f"Evicted {len(lru_entries)} entries from semantic cache")
        
        except Exception as e:
            logger.error(f"Error during cache eviction: {e}")
    
    async def delete(self, key: str) -> bool:
        """
        Delete a value from cache.
        
        Args:
            key: Cache key
            
        Returns:
            True if key existed and was deleted, False otherwise
        """
        try:
            result = await self.redis_client.delete(key)
            await self.redis_client.zrem(self.lru_key, key)
            return result > 0
        except Exception as e:
            logger.error(f"Error deleting cache key {key}: {e}")
            return False
    
    async def invalidate(self, session_id: str) -> bool:
        """
        Invalidate all cache entries for a session.
        
        Args:
            session_id: Session identifier
            
        Returns:
            True if successful, False otherwise
        """
        try:
            pattern = f"{self.cache_prefix}:{session_id}:*"
            keys = []
            async for key in self.redis_client.scan_iter(match=pattern):
                keys.append(key)
            
            if keys:
                await self.redis_client.delete(*keys)
                await self.redis_client.zrem(self.lru_key, *keys)
                logger.info(f"Invalidated {len(keys)} cache entries for session {session_id}")
            
            return True
        except Exception as e:
            logger.error(f"Error invalidating cache for session {session_id}: {e}")
            return False
    
    async def exists(self, key: str) -> bool:
        """
        Check if a key exists in cache.
        
        Args:
            key: Cache key
            
        Returns:
            True if key exists, False otherwise
        """
        try:
            return await self.redis_client.exists(key) > 0
        except Exception as e:
            logger.error(f"Error checking cache key {key}: {e}")
            return False
    
    async def clear(self) -> bool:
        """
        Clear all entries from cache.
        
        Returns:
            True if successful, False otherwise
        """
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
        """
        Get cache statistics.
        
        Returns:
            Dictionary containing cache statistics
        """
        try:
            # Update current size
            pattern = f"{self.cache_prefix}:*:*"
            count = 0
            async for _ in self.redis_client.scan_iter(match=pattern):
                count += 1
            
            return {
                "semantic_cache_hits": self.stats.semantic_cache_hits,
                "semantic_cache_misses": self.stats.semantic_cache_misses,
                "hit_rate": self.stats.semantic_hit_rate,
                "avg_similarity_score": self.stats.avg_similarity_score,
                "eviction_count": self.stats.eviction_count,
                "current_size": count,
                "max_size": self.max_entries,
                "timestamp": self.stats.timestamp.isoformat()
            }
        except Exception as e:
            logger.error(f"Error getting cache stats: {e}")
            return {}
    
    async def _update_stats(self) -> None:
        """Update statistics in Redis."""
        try:
            await self.redis_client.setex(
                self.stats_key,
                86400,  # 24 hours
                json.dumps(self.stats.model_dump(), default=str)
            )
        except Exception as e:
            logger.error(f"Error updating cache stats: {e}")
