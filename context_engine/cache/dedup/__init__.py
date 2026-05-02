# cache/dedup — Layer 2: Dedup guard (page refresh, double-submit, browser back/forward)
from context_engine.cache.dedup.cache_interceptor import CacheInterceptor
from context_engine.cache.dedup.exact_match_cache import ExactMatchCache
from context_engine.cache.dedup.tiered_cache import TieredCache
from context_engine.cache.dedup.cache_stats import CacheStats

__all__ = ["CacheInterceptor", "ExactMatchCache", "TieredCache", "CacheStats"]
