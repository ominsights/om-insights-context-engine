# context_engine/cache/semantic_cache_v2.py
"""
Tier 2: Semantic Cache V2 — Redis Vector Search with HNSW indexing.

Replaces the O(n) Python-side brute-force scan with O(log n) server-side KNN.
Single Redis round-trip. Embeddings stored as binary FLOAT32.
Pre-filtered by scope_key using Redis Search hybrid query.

Requirements:
- Redis >= 7.x with RediSearch module (or Redis Stack)
- AWS ElastiCache Serverless supports vector search as of late 2024

Fallback:
- If Redis doesn't support FT.SEARCH, this tier is silently disabled.
  Tier 1 (exact match) still works independently.
"""

import json
import time
import uuid
from typing import Optional, Dict, Any, List

from redis.asyncio import Redis as AsyncRedis

from context_engine.cache.cache_scope import CacheScope
from context_engine.cache.embedding_service import LocalEmbeddingService
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("semantic-cache-v2")


class SemanticCacheV2:
    """
    Semantic cache using Redis Vector Search (HNSW index).

    Key structure: cache:sem:{uuid} (Redis JSON documents)
    Index: idx:semantic_cache_v2 (HNSW on embedding field, TAG on scope_key)
    """

    INDEX_NAME = "idx:semantic_cache_v2"
    PREFIX = "cache:sem:"

    def __init__(
        self,
        redis_client: AsyncRedis,
        embedding_service: LocalEmbeddingService,
        similarity_threshold: float = 0.92,
        default_ttl: int = 600,
        max_entries_per_scope: int = 50,
        hnsw_m: int = 16,
        hnsw_ef_construction: int = 200,
        hnsw_ef_runtime: int = 50,
    ):
        """
        Initialize semantic cache V2.

        Args:
            redis_client: Async Redis client (must support RediSearch)
            embedding_service: Local embedding generator
            similarity_threshold: Minimum cosine similarity for cache hit (default: 0.92)
            default_ttl: Entry TTL in seconds (default: 600)
            max_entries_per_scope: Max entries per business scope (default: 50)
            hnsw_m: HNSW connections per node (default: 16)
            hnsw_ef_construction: HNSW construction quality (default: 200)
            hnsw_ef_runtime: HNSW search quality (default: 50)
        """
        self.redis = redis_client
        self.embedder = embedding_service
        self.similarity_threshold = similarity_threshold
        self.default_ttl = default_ttl
        self.max_entries_per_scope = max_entries_per_scope
        self.hnsw_m = hnsw_m
        self.hnsw_ef_construction = hnsw_ef_construction
        self.hnsw_ef_runtime = hnsw_ef_runtime
        self._index_available: Optional[bool] = None

    async def ensure_index(self) -> bool:
        """
        Create HNSW vector index if it doesn't exist.

        Call during app startup. If Redis doesn't support FT.CREATE,
        this tier is silently disabled.

        Returns:
            True if index is available, False if Redis doesn't support vector search
        """
        try:
            await self.redis.ft(self.INDEX_NAME).info()
            self._index_available = True
            logger.info(f"Semantic cache index '{self.INDEX_NAME}' already exists")
            return True
        except Exception as e:
            error_str = str(e).lower()
            # Index doesn't exist — try to create it
            if "unknown index" in error_str or "no such index" in error_str:
                return await self._create_index()
            # Redis doesn't support FT commands at all
            if "unknown command" in error_str or "err unknown" in error_str:
                logger.warning(
                    "Redis does not support RediSearch/vector search. "
                    "Tier 2 (semantic cache) disabled. Tier 1 (exact match) still active."
                )
                self._index_available = False
                return False
            # Some other error — try creating anyway
            return await self._create_index()

    async def _create_index(self) -> bool:
        """Create the HNSW vector search index."""
        try:
            from redis.commands.search.field import TagField, NumericField, TextField, VectorField
            from redis.commands.search.indexDefinition import IndexDefinition, IndexType

            schema = (
                TagField("$.business_id", as_name="business_id"),
                TagField("$.scope_key", as_name="scope_key"),
                NumericField("$.timestamp", as_name="timestamp"),
                TextField("$.query_text", as_name="query_text", no_stem=True),
                VectorField(
                    "$.embedding",
                    "HNSW",
                    {
                        "TYPE": "FLOAT32",
                        "DIM": self.embedder.dimension,
                        "DISTANCE_METRIC": "COSINE",
                        "M": self.hnsw_m,
                        "EF_CONSTRUCTION": self.hnsw_ef_construction,
                        "EF_RUNTIME": self.hnsw_ef_runtime,
                    },
                    as_name="embedding",
                ),
            )
            definition = IndexDefinition(
                prefix=[self.PREFIX], index_type=IndexType.JSON
            )
            await self.redis.ft(self.INDEX_NAME).create_index(
                schema, definition=definition
            )
            self._index_available = True
            logger.info(
                f"Created semantic cache index '{self.INDEX_NAME}' "
                f"(dim={self.embedder.dimension}, M={self.hnsw_m})"
            )
            return True
        except Exception as e:
            logger.warning(f"Failed to create vector index: {e}. Tier 2 disabled.")
            self._index_available = False
            return False

    @property
    def is_available(self) -> bool:
        """Whether the vector index is available."""
        return self._index_available is True

    async def get_similar(
        self, query: str, scope: CacheScope
    ) -> Optional[Dict[str, Any]]:
        """
        Vector similarity search — O(log n), server-side, single round-trip.

        Args:
            query: User query text
            scope: Cache scope for pre-filtering

        Returns:
            Cached response dict with similarity_score if hit, None otherwise
        """
        if not self.is_available:
            return None

        try:
            from redis.commands.search.query import Query

            query_bytes = self.embedder.generate_bytes(query)
            safe_scope = scope.tag_safe_scope_key

            # KNN search pre-filtered by scope_key
            q = (
                Query(
                    f"(@scope_key:{{{safe_scope}}})=>[KNN 3 @embedding $vec AS distance]"
                )
                .sort_by("distance")
                .return_fields("distance", "$.response", "$.response_mode", "$.query_text", "$.timestamp")
                .paging(0, 3)
                .dialect(2)
            )

            results = await self.redis.ft(self.INDEX_NAME).search(
                q, query_params={"vec": query_bytes}
            )

            for doc in results.docs:
                # Redis COSINE distance: 0 = identical, 2 = opposite
                distance = float(doc.distance)
                similarity = 1 - distance
                if similarity >= self.similarity_threshold:
                    return {
                        "response": getattr(doc, "$.response", ""),
                        "response_mode": getattr(doc, "$.response_mode", "auto"),
                        "similarity_score": similarity,
                        "query_text": getattr(doc, "$.query_text", ""),
                        "cache_tier": "semantic",
                    }

            return None

        except Exception as e:
            logger.warning(f"Semantic cache search failed: {e}")
            return None

    async def set_response(
        self,
        query: str,
        scope: CacheScope,
        response: str,
        response_mode: str = None,
        metadata: Optional[Dict[str, Any]] = None,
        ttl: Optional[int] = None,
    ) -> bool:
        """
        Store query embedding + response as Redis JSON document.

        Args:
            query: User query text
            scope: Cache scope
            response: LLM response text
            response_mode: Response format mode
            metadata: Optional metadata dict
            ttl: Optional TTL override

        Returns:
            True if stored successfully
        """
        if not self.is_available:
            return False

        try:
            embedding = self.embedder.generate(query)
            doc_id = f"{self.PREFIX}{uuid.uuid4().hex[:12]}"

            doc = {
                "business_id": scope.business_id,
                "scope_key": scope.tag_safe_scope_key,
                "query_text": query,
                "response": response,
                "response_mode": response_mode or "auto",
                "embedding": embedding,
                "timestamp": time.time(),
                "metadata": metadata or {},
            }

            await self.redis.json().set(doc_id, "$", doc)
            await self.redis.expire(doc_id, ttl or self.default_ttl)
            return True

        except Exception as e:
            logger.warning(f"Semantic cache write failed: {e}")
            return False

    async def invalidate_business(self, business_id: str) -> int:
        """
        Delete all semantic cache entries for a business.

        Uses FT.SEARCH to find matching docs, then deletes them.

        Args:
            business_id: Business identifier

        Returns:
            Number of entries deleted
        """
        if not self.is_available:
            return 0

        try:
            from redis.commands.search.query import Query

            q = (
                Query(f"@business_id:{{{business_id}}}")
                .paging(0, 10000)
                .no_content()
            )
            results = await self.redis.ft(self.INDEX_NAME).search(q)
            if results.docs:
                keys = [doc.id for doc in results.docs]
                await self.redis.delete(*keys)
                logger.info(
                    f"Invalidated {len(keys)} semantic cache entries for business {business_id}"
                )
                return len(keys)
            return 0

        except Exception as e:
            logger.warning(f"Semantic cache invalidation failed: {e}")
            return 0

    async def clear(self) -> bool:
        """Clear all semantic cache entries and drop the index."""
        try:
            # Drop index (also deletes indexed documents if DD flag used)
            if self.is_available:
                try:
                    await self.redis.ft(self.INDEX_NAME).dropindex(delete_documents=True)
                except Exception:
                    pass
            # Clean up any remaining keys
            keys = []
            async for key in self.redis.scan_iter(match=f"{self.PREFIX}*", count=500):
                keys.append(key)
            if keys:
                await self.redis.delete(*keys)
            self._index_available = None
            return True
        except Exception as e:
            logger.warning(f"Semantic cache clear failed: {e}")
            return False
