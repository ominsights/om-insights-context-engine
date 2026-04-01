"""
Caching implementations for the Context Engine.

Tiered cache architecture:
  Tier 1 — ExactMatchCache (deterministic hash, < 1ms)
  Tier 2 — SemanticCacheV2 (HNSW vector search, < 10ms)
  TieredCache — orchestrator (Tier 1 → Tier 2 → miss)
"""
# Legacy (deprecated — kept for rollback safety)
from context_engine.cache.semantic_cache import SemanticCache

# Current
from context_engine.cache.mcp_tool_cache import MCPToolCache
from context_engine.cache.cache_interceptor import CacheInterceptor

# V2 tiered cache system
from context_engine.cache.cache_scope import CacheScope
from context_engine.cache.cache_stats import CacheStats
from context_engine.cache.embedding_service import LocalEmbeddingService
from context_engine.cache.exact_match_cache import ExactMatchCache
from context_engine.cache.semantic_cache_v2 import SemanticCacheV2
from context_engine.cache.tiered_cache import TieredCache

__all__ = [
    # Legacy
    "SemanticCache",
    # Current
    "MCPToolCache",
    "CacheInterceptor",
    # V2 tiered cache
    "CacheScope",
    "CacheStats",
    "LocalEmbeddingService",
    "ExactMatchCache",
    "SemanticCacheV2",
    "TieredCache",
]
