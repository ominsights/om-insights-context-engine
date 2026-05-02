# context_engine/cache/__init__.py
"""
Cache subsystem — three-layer architecture.

cache/
├── core/           Shared primitives (reusable across all layers)
│   ├── similarity_evaluator.py   Semantic matching primitive
│   ├── embedding_service.py      Local embedding model
│   └── cache_scope.py            Scope key builder
│
├── dedup/          Layer 2: Dedup guard (page refresh, double-submit)
│   ├── exact_match_cache.py      Tier 1 exact match
│   ├── semantic_cache_v2.py      Tier 2 semantic (OFF, dormant)
│   ├── tiered_cache.py           Tier 1 + Tier 2 orchestrator
│   ├── cache_interceptor.py      Wraps service with dedup check
│   └── cache_stats.py            Distributed Redis counters
│
└── tool/           Layer 1: Tool result cache (semantic + exact)
    └── mcp_tool_cache.py         Semantic + exact tool result cache
"""

from context_engine.cache.dedup.cache_interceptor import CacheInterceptor
from context_engine.cache.core.cache_scope import CacheScope
from context_engine.cache.dedup.cache_stats import CacheStats
from context_engine.cache.core.embedding_service import LocalEmbeddingService
from context_engine.cache.dedup.exact_match_cache import ExactMatchCache
from context_engine.cache.tool.mcp_tool_cache import MCPToolCache
from context_engine.cache.dedup.semantic_cache_v2 import SemanticCacheV2
from context_engine.cache.core.similarity_evaluator import SimilarityEvaluator
from context_engine.cache.dedup.tiered_cache import TieredCache

__all__ = [
	"MCPToolCache", "CacheInterceptor", "CacheScope", "CacheStats",
	"LocalEmbeddingService", "ExactMatchCache", "SemanticCacheV2",
	"SimilarityEvaluator", "TieredCache",
]
