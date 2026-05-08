# cache/core — shared primitives reusable across all cache layers
from context_engine.cache.core.embedding_service import LocalEmbeddingService
from context_engine.cache.core.similarity_evaluator import SimilarityEvaluator
from context_engine.cache.core.cache_scope import CacheScope
from context_engine.cache.core.base_cache import BaseCache, CacheEntry, CacheStatistics

__all__ = [
    "BaseCache",
    "CacheEntry",
    "CacheScope",
    "CacheStatistics",
    "LocalEmbeddingService",
    "SimilarityEvaluator",
]
