# cache/core — shared primitives reusable across all cache layers
from context_engine.cache.core.embedding_service import LocalEmbeddingService
from context_engine.cache.core.similarity_evaluator import SimilarityEvaluator
from context_engine.cache.core.cache_scope import CacheScope

__all__ = [
    "CacheScope",
    "LocalEmbeddingService",
    "SimilarityEvaluator",
]
