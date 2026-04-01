# context_engine/di/context_engine_container.py
"""
Context Engine Feature Container.

Extends CoreInfraContainer with Context Engine specific components:
- Phases (PreLLM, LLM, PostLLM)
- MCP client
- Caching (semantic, tool)
- Context Engine service

Architecture:
┌─────────────────────────────────────────────────────────────────────┐
│  CoreInfraContainer (inherited)                                     │
│  ├── config, core, mongo_adapter, session_memory_store              │
│  ├── summary_store, static_resource_store, llm                      │
│  └── async_redis_client, performance_metrics, telemetry             │
├─────────────────────────────────────────────────────────────────────┤
│  ContextEngineContainer (this file)                                 │
│  ├── MCP (tool_cache, mcp_client)                                   │
│  ├── Caching (semantic_cache)                                       │
│  ├── Context Components (context_loader, persistence, prompt)       │
│  ├── Phases (pre_llm, llm, post_llm)                                │
│  └── Service (context_engine_service, cache_interceptor)            │
└─────────────────────────────────────────────────────────────────────┘

To extend further:
    class CustomContainer(ContextEngineContainer):
        # Add custom providers
        custom_service = providers.Singleton(CustomService, ...)
"""

from dependency_injector import containers, providers

from context_engine.cache.cache_interceptor import CacheInterceptor
from context_engine.cache.mcp_tool_cache import MCPToolCache
# Caching (legacy)
from context_engine.cache.semantic_cache import SemanticCache
# Caching (V2 tiered)
from context_engine.cache.cache_scope import CacheScope
from context_engine.cache.cache_stats import CacheStats
from context_engine.cache.embedding_service import LocalEmbeddingService
from context_engine.cache.exact_match_cache import ExactMatchCache
from context_engine.cache.semantic_cache_v2 import SemanticCacheV2
from context_engine.cache.tiered_cache import TieredCache
from context_engine.di.core_infra_container import (CoreInfraContainer, validate_core_configuration, )
# MCP
from context_engine.di.mcp_client_container import MCPClientContainer
from context_engine.exceptions.configuration import ConfigurationError
# Fusion (context assembly)
from context_engine.fusion.mcp_context_assembler import DefaultMCPContextAssembler
from context_engine.fusion.message_builder import DefaultMessageBuilder
from context_engine.fusion.prompt_builder import PromptBuilder
from context_engine.fusion.prompt_composer import PromptComposer
from context_engine.fusion.smart_context_manager import SmartContextManager
# Context components
from context_engine.memory.context_loader import ContextLoader
from context_engine.memory.parallel_context_loader import ParallelContextLoader
from context_engine.memory.persistence_coordinator import PersistenceCoordinator
from context_engine.phases.llm import DefaultLLMPhase
from context_engine.phases.post_llm import DefaultPostLLMPhase
# Phases
from context_engine.phases.pre_llm import DefaultPreLLMPhase
# Service
from context_engine.service.context_engine_service import ContextEngineService
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine")


def validate_container_configuration(container: containers.DeclarativeContainer) -> None:
    """Validate full Context Engine configuration (core + MCP)."""
    # First validate core infrastructure
    validate_core_configuration(container)

    # Then validate MCP-specific config
    try:
        mcp_servers = container.config.mcp.servers()
        if not mcp_servers:
            raise ConfigurationError("MCP servers configuration is required", details={"key": "mcp.servers"})
    except ConfigurationError:
        raise
    except Exception as e:
        raise ConfigurationError(f"Failed to validate MCP configuration: {str(e)}", details={"error": str(e)})

    logger.info("Context Engine configuration validated successfully")


class ContextEngineContainer(CoreInfraContainer):
    """
    Context Engine Feature Container.
    
    Extends CoreInfraContainer with Context Engine specific components.
    Inherits all core infrastructure (config, stores, LLM, telemetry).
    
    Components added:
    - MCP client and tool cache
    - Semantic cache
    - Context loader and persistence coordinator
    - Prompt builder
    - Phases (pre_llm, llm, post_llm)
    - Context Engine service
    - Cache interceptor
    
    Usage:
        container = ContextEngineContainer()
        validate_container_configuration(container)
        service = container.context_engine_service()
    """

    wiring_config = containers.WiringConfiguration(modules=["context_engine.handler"])

    # ═══════════════════════════════════════════════════════════════════════════
    # MCP COMPONENTS
    # ═══════════════════════════════════════════════════════════════════════════

    mcp_tool_cache = providers.Singleton(MCPToolCache, redis_client=CoreInfraContainer.async_redis_client,
                                         default_ttl=CoreInfraContainer.config.caching.tool_cache.default_ttl,
                                         tool_ttl_config=CoreInfraContainer.config.caching.tool_cache.tool_specific_ttl, )

    mcp = providers.Container(MCPClientContainer, config=CoreInfraContainer.config.mcp, tool_cache=mcp_tool_cache,
                              shared_llm=CoreInfraContainer.llm, )

    # ═══════════════════════════════════════════════════════════════════════════
    # CACHING
    # ═══════════════════════════════════════════════════════════════════════════

    # Legacy semantic cache (deprecated — kept for rollback)
    semantic_cache = providers.Singleton(SemanticCache, redis_client=CoreInfraContainer.async_redis_client,
                                         openai_api_key=CoreInfraContainer.config.llm.api_key,
                                         embedding_model_name="text-embedding-3-small",
                                         similarity_threshold=CoreInfraContainer.config.caching.semantic_cache.similarity_threshold,
                                         ttl_seconds=CoreInfraContainer.config.caching.semantic_cache.ttl_seconds,
                                         max_entries=CoreInfraContainer.config.caching.semantic_cache.max_entries,
                                         max_entries_per_scope=CoreInfraContainer.config.caching.semantic_cache.max_entries_per_scope, )

    # V2 Tiered Cache Components
    embedding_service = providers.Singleton(
        LocalEmbeddingService,
        model_name=CoreInfraContainer.config.caching.semantic_cache.embedding_model,
    )

    exact_match_cache = providers.Singleton(
        ExactMatchCache,
        redis_client=CoreInfraContainer.async_redis_client,
        default_ttl=CoreInfraContainer.config.caching.semantic_cache.ttl_seconds,
    )

    semantic_cache_v2 = providers.Singleton(
        SemanticCacheV2,
        redis_client=CoreInfraContainer.async_redis_client,
        embedding_service=embedding_service,
        similarity_threshold=CoreInfraContainer.config.caching.semantic_cache.similarity_threshold,
        default_ttl=CoreInfraContainer.config.caching.semantic_cache.ttl_seconds,
        max_entries_per_scope=CoreInfraContainer.config.caching.semantic_cache.max_entries_per_scope,
    )

    cache_stats = providers.Singleton(
        CacheStats,
        redis_client=CoreInfraContainer.async_redis_client,
    )

    tiered_cache = providers.Singleton(
        TieredCache,
        exact_cache=exact_match_cache,
        semantic_cache=semantic_cache_v2,
        stats=cache_stats,
        enabled=CoreInfraContainer.config.caching.semantic_cache.enabled,
        tier2_enabled=CoreInfraContainer.config.caching.semantic_cache.tier2_enabled,
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # CONTEXT COMPONENTS
    # ═══════════════════════════════════════════════════════════════════════════

    prompt_composer = providers.Singleton(PromptComposer.from_yaml)

    message_builder = providers.Singleton(DefaultMessageBuilder,
                                          prompt_composer=prompt_composer)

    smart_context_manager = providers.Singleton(SmartContextManager, reranker=None,
        # Can inject a reranker implementation later
        token_counter=None,  # Uses tiktoken by default
        max_tokens=CoreInfraContainer.config.performance.max_context_tokens, )

    prompt_builder = providers.Singleton(PromptBuilder, message_builder=message_builder,
        context_manager=smart_context_manager, )

    parallel_context_loader = providers.Singleton(ParallelContextLoader, summary_store=CoreInfraContainer.summary_store,
                                                  resource_loader=CoreInfraContainer.static_resource_store,
                                                  timeout=2.0, )

    context_loader = providers.Singleton(ContextLoader, store=CoreInfraContainer.session_memory_store,
                                         language_model=CoreInfraContainer.llm,
                                         max_token_limit=CoreInfraContainer.config.memory.max_token_limit,
                                         summary_store=CoreInfraContainer.summary_store, )

    persistence_coordinator = providers.Singleton(PersistenceCoordinator,
                                                  session_memory_store=CoreInfraContainer.session_memory_store,
                                                  summary_store=CoreInfraContainer.summary_store,
                                                  language_model=CoreInfraContainer.llm,
                                                  max_token_limit=CoreInfraContainer.config.memory.max_token_limit,
                                                  rollup_every_n_turns=CoreInfraContainer.config.memory.rollup_every_n_turns,
                                                  keep_last_messages=CoreInfraContainer.config.memory.keep_last_messages,
                                                  compression_enabled=CoreInfraContainer.config.memory.compression_enabled,
                                                  compression_threshold=CoreInfraContainer.config.memory.compression_threshold,
                                                  compression_target=CoreInfraContainer.config.memory.compression_target,
                                                  compression_keep_recent=CoreInfraContainer.config.memory.compression_keep_recent, )

    # ═══════════════════════════════════════════════════════════════════════════
    # PHASES
    # ═══════════════════════════════════════════════════════════════════════════

    mcp_context_assembler = providers.Singleton(DefaultMCPContextAssembler)

    pre_llm_phase = providers.Singleton(DefaultPreLLMPhase, context_loader=context_loader,
                                        parallel_loader=parallel_context_loader, mcp_assembler=mcp_context_assembler,
                                        tool_executor=mcp.mcp_client, prompt_builder=prompt_builder, )

    llm_phase = providers.Singleton(DefaultLLMPhase, llm_model=CoreInfraContainer.llm, timeout_seconds=60, )

    post_llm_phase = providers.Singleton(DefaultPostLLMPhase, persistence_coordinator=persistence_coordinator,
                                         timeout_seconds=30, )

    # ═══════════════════════════════════════════════════════════════════════════
    # SERVICE
    # ═══════════════════════════════════════════════════════════════════════════

    context_engine_service = providers.Singleton(ContextEngineService, pre_llm_phase=pre_llm_phase, llm_phase=llm_phase,
                                                 post_llm_phase=post_llm_phase,
                                                 telemetry=CoreInfraContainer.telemetry_coordinator, )

    cache_interceptor = providers.Singleton(CacheInterceptor, service=context_engine_service,
                                            tiered_cache=tiered_cache,
                                            enabled=CoreInfraContainer.config.caching.semantic_cache.enabled, )
