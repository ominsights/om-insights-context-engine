"""Caching and embedding providers for Context Engine."""

from dependency_injector import containers, providers

from context_engine.cache.core.embedding_service import LocalEmbeddingService
from context_engine.cache.core.similarity_evaluator import SimilarityEvaluator
from context_engine.cache.response.stats import CacheStats
from context_engine.cache.response.exact_cache import ExactMatchCache
from context_engine.cache.response.tiered_cache import TieredResponseCache
from context_engine.cache.response.session_semantic_cache import SessionSemanticCache
from context_engine.cache.tool.mcp_tool_cache import MCPToolCache


class CachingContainer(containers.DeclarativeContainer):
    """Owns response-cache, tool-cache, and optional local embedding wiring."""

    wiring_config = containers.WiringConfiguration()

    config = providers.Configuration()
    redis_client = providers.Dependency()

    embedding_service = providers.Singleton(
        LocalEmbeddingService,
        model_name=config.caching.semantic_cache.embedding_model,
    )

    similarity_evaluator = providers.Singleton(
        SimilarityEvaluator,
        embedding_service=embedding_service,
        default_threshold=0.85,
    )

    mcp_tool_cache = providers.Singleton(
        MCPToolCache,
        redis_client=redis_client,
        default_ttl=config.caching.tool_cache.default_ttl,
        tool_ttl_config=config.caching.tool_cache.tool_specific_ttl,
        similarity_evaluator=similarity_evaluator,
        similarity_threshold=config.caching.tool_cache.similarity_threshold,
        max_entries_per_scope=config.caching.tool_cache.max_entries_per_scope,
        semantic_enabled=config.caching.tool_cache.semantic_enabled,
        semantic_tools=config.caching.tool_cache.search_tools,
    )

    exact_match_cache = providers.Singleton(
        ExactMatchCache,
        redis_client=redis_client,
        default_ttl=config.caching.semantic_cache.ttl_seconds,
    )

    session_semantic_cache = providers.Singleton(
        SessionSemanticCache,
        redis_client=redis_client,
        similarity_evaluator=similarity_evaluator,
        similarity_threshold=config.caching.session_cache.similarity_threshold,
        ttl_seconds=config.caching.session_cache.ttl_seconds,
        max_entries_per_scope=config.caching.session_cache.max_entries_per_scope,
    )

    cache_stats = providers.Singleton(CacheStats, redis_client=redis_client)

    tiered_cache = providers.Singleton(
        TieredResponseCache,
        exact_cache=exact_match_cache,
        semantic_cache=session_semantic_cache,
        stats=cache_stats,
        enabled=config.caching.semantic_cache.enabled,
        tier2_enabled=config.caching.session_cache.enabled,
        tier2_requires_policy_opt_in=config.caching.session_cache.require_policy_opt_in,
    )
