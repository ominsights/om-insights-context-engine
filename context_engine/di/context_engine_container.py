# context_engine/di/context_engine_container.py
import os
from typing import Any
from dependency_injector import containers, providers

from context_engine.fusion.message_builder import DefaultMessageBuilder
from context_engine.memory.session_memory.redis_session_memory_store import RedisSessionMemoryStore
from context_engine.memory.session_memory.inmemory_session_memory_store import InMemorySessionMemoryStore
from context_engine.memory.context_loader import ContextLoader
from context_engine.memory.persistence_coordinator import PersistenceCoordinator
from context_engine.resources.resource_loader import ResourceLoader
from context_engine.fusion.prompt_builder import PromptBuilder
from context_engine.memory.parallel_context_loader import ParallelContextLoader
from context_engine.fusion.smart_context_manager import SmartContextManager
from context_engine.memory.business_memory.business_memory_store import BusinessSummaryStore
from context_engine.service.context_engine_service import ContextEngineService
from context_engine.config.validator import ConfigValidator
from context_engine.exceptions.configuration import ConfigurationError
from context_engine.metrics.performance_metrics import PerformanceMetrics
from context_engine.observability import TelemetryCoordinator
from context_engine.cache.semantic_cache import SemanticCache
from context_engine.cache.mcp_tool_cache import MCPToolCache
from context_engine.cache.cache_interceptor import CacheInterceptor
from shared_layer.core_container import CoreContainer
from shared_layer.logging.logger import Logger
from shared_layer.adapters.mongodb_adapter import MongoDBAdapter
from context_engine.di.mcp_client_container import MCPClientContainer

# LLM imports
from langchain_openai import ChatOpenAI

logger = Logger()


def provide_session_memory_store(core, config: dict):
    """
    Provide session memory store based on configuration.
    
    Uses in-memory store if configured, otherwise uses Redis from core container.
    """
    session_mem_cfg = config.get("session_memory", {})
    
    if session_mem_cfg.get("use_inmemory_store", False):
        logger.info("Using InMemorySessionMemoryStore")
        return InMemorySessionMemoryStore(
            ttl_seconds=session_mem_cfg.get("ttl_seconds", 3600),
            max_messages=session_mem_cfg.get("max_messages", 40),
        )
    else:
        # Get the redis_client from the aws_clients provider (reuses existing logic)
        redis_client = core().aws_clients().redis_client
        logger.info("Using RedisSessionMemoryStore with shared Redis client")
        return RedisSessionMemoryStore(
            redis_client,
            ttl_seconds=session_mem_cfg.get("ttl_seconds", 86400),
            max_messages=session_mem_cfg.get("max_messages", 50),
        )


def get_config_value(container: containers.DeclarativeContainer, key_path: str, default: Any = None) -> Any:
    """
    Get a configuration value from a container using dot notation in a type-safe manner.
    
    Args:
        container: The container instance
        key_path: Dot-separated path to the configuration key (e.g., "mongo.uri")
        default: Default value to return if key is not found
        
    Returns:
        The configuration value or default if not found
        
    Example:
        >>> get_config_value(container, "mongo.uri")
        "mongodb://localhost:27017"
    """
    try:
        keys = key_path.split(".")
        value = container.config
        
        for key in keys:
            value = getattr(value, key)
        
        result = value() if callable(value) else value
        return result if result is not None else default
    except (AttributeError, KeyError, Exception):
        return default


def get_mongo_uri(container: containers.DeclarativeContainer) -> str:
    """
    Get MongoDB URI from container configuration.
    
    Args:
        container: The container instance
        
    Returns:
        MongoDB connection URI
        
    Raises:
        ConfigurationError: If MongoDB URI is not configured
    """
    uri = get_config_value(container, "mongo.uri")
    if not uri:
        raise ConfigurationError(
            "MongoDB URI is not configured",
            config_key="mongo.uri"
        )
    return uri


def get_mcp_timeout(container: containers.DeclarativeContainer) -> int:
    """
    Get MCP timeout from container configuration.
    
    Args:
        container: The container instance
        
    Returns:
        MCP timeout in seconds (default: 600)
    """
    return get_config_value(container, "mcp.timeout", default=600)


def get_session_ttl(container: containers.DeclarativeContainer) -> int:
    """
    Get session memory TTL from container configuration.
    
    Args:
        container: The container instance
        
    Returns:
        Session TTL in seconds (default: 86400)
    """
    return get_config_value(container, "session_memory.ttl_seconds", default=86400)


def is_inmemory_session_store(container: containers.DeclarativeContainer) -> bool:
    """
    Check if in-memory session store is enabled in container configuration.
    
    Args:
        container: The container instance
        
    Returns:
        True if in-memory store is enabled, False for Redis
    """
    return get_config_value(container, "session_memory.use_inmemory_store", default=True)


def validate_container_configuration(container: containers.DeclarativeContainer) -> None:
    """
    Validate the configuration of a container instance.
    
    This function extracts configuration from the container and validates it
    using the ConfigValidator. It should be called after container initialization.
    
    Args:
        container: The container instance to validate
        
    Raises:
        ConfigurationError: If configuration validation fails
    """
    # Convert configuration provider to dictionary
    config_dict = {}
    
    # Extract configuration values from the container
    try:
        # Manually extract known configuration sections
        config_dict = {
            'mongo': {
                'uri': container.config.mongo.uri(),
                'db_name': container.config.mongo.db_name(),
                'collection_name': container.config.mongo.collection_name(),
            },
            'mcp': {
                'timeout': container.config.mcp.timeout(),
                'servers': container.config.mcp.servers(),
                'llm': {
                    'model': container.config.mcp.llm.model(),
                    'temperature': container.config.mcp.llm.temperature(),
                    'api_key': container.config.mcp.llm.api_key(),
                },
                'postprocessing': {
                    'aoss_threshold': container.config.mcp.postprocessing.aoss_threshold(),
                }
            },
            'session_memory': {
                'use_inmemory_store': container.config.session_memory.use_inmemory_store(),
                'ttl_seconds': container.config.session_memory.get('ttl_seconds', 86400),
                'max_messages': container.config.session_memory.get('max_messages', 50),
            }
        }
    except Exception as e:
        raise ConfigurationError(
            f"Failed to extract configuration for validation: {str(e)}",
            details={"error": str(e)}
        )
    
    # Validate using ConfigValidator
    ConfigValidator.validate_all(config_dict)
    
    logger.info("Container configuration validated successfully")


class ContextEngineContainer(containers.DeclarativeContainer):
    """
    Dependency Injection Container for Context Engine.
    
    This container manages the lifecycle of all services and their dependencies.
    Configuration is loaded from YAML and validated at initialization.
    """

    wiring_config = containers.WiringConfiguration(modules=["context_engine.handler"])

    # Load Configurations
    config = providers.Configuration()
    config.from_yaml(
        os.path.join(os.path.dirname(__file__), '..', 'config', 'context_engine_config.yaml')
    )


    # Core Shared Container (AWS clients, Logging, etc)
    core = providers.Container(CoreContainer)

    # MongoDB Adapter (for long-term summaries)
    mongo_adapter = providers.Singleton(
        MongoDBAdapter,
        mongo_uri=config.mongo.uri,
        db_name=config.mongo.db_name,
    )

    # Session Memory Store (Redis or InMemory via config)
    session_memory_store = providers.Singleton(
        provide_session_memory_store,
        core=core,
        config=config,
    )

    # Business Summaries Store
    summary_store = providers.Singleton(
        BusinessSummaryStore,
        repository=mongo_adapter,
        collection_name=config.mongo.collection_name,
    )

    # Static Resources
    static_resource_store = providers.Singleton(
        ResourceLoader,
        repository=mongo_adapter,
        collection_name="static_resources",
    )

    # Redis client factory (for accessing redis_client from core container)
    redis_client_factory = providers.Factory(
        lambda aws_clients: aws_clients().redis_client,
        aws_clients=core.provided.aws_clients
    )

    # MCP Tool Cache (for tool result caching) - defined early so it can be passed to MCP container
    mcp_tool_cache = providers.Singleton(
        MCPToolCache,
        redis_client=redis_client_factory,
        default_ttl=config.caching.tool_cache.get('default_ttl', 300),
        tool_ttl_config=config.caching.tool_cache.get('tool_specific_ttl', {}),
    )

    # --- Shared LLM (used by service, memory, and MCP) ---
    # This is the single source of truth for LLM configuration
    # Both the service layer and MCP client will use this same instance
    llm = providers.Singleton(
        ChatOpenAI,
        model=config.llm.model,
        temperature=config.llm.temperature,
        api_key=config.llm.api_key
    )

    # Mount the MCP subcontainer (fully pluggable)
    # Pass the shared LLM to MCP container
    mcp = providers.Container(
        MCPClientContainer,
        config=config.mcp,
        tool_cache=mcp_tool_cache,
        shared_llm=llm,  # Pass shared LLM to MCP
    )

    # --- Message builder (system/resources/summaries assembly) ---
    message_builder = providers.Singleton(DefaultMessageBuilder)

    # Prompt Builder
    prompt_builder = providers.Singleton(
        PromptBuilder,
        message_builder=message_builder,
    )


    # Parallel Context Loader (for concurrent loading)
    parallel_context_loader = providers.Singleton(
        ParallelContextLoader,
        session_memory_store=session_memory_store,
        summary_store=summary_store,
        resource_loader = static_resource_store,
        timeout=2.0,  # 2 second timeout for parallel operations
    )

    # Performance Metrics (for monitoring and observability)
    performance_metrics = providers.Singleton(
        PerformanceMetrics,
        redis_client=redis_client_factory,
        retention_hours=config.performance.get('metrics_retention_hours', 24),
    )

    # Semantic Cache (for query response caching)
    semantic_cache = providers.Singleton(
        SemanticCache,
        redis_client=redis_client_factory,
        embedding_model_name=config.caching.semantic_cache.get('embedding_model', 'sentence-transformers/all-MiniLM-L6-v2'),
        similarity_threshold=config.caching.semantic_cache.get('similarity_threshold', 0.92),
        ttl_seconds=config.caching.semantic_cache.get('ttl_seconds', 3600),
        max_entries=config.caching.semantic_cache.get('max_entries', 10000),
    )

    # Smart Context Manager (for context window optimization)
    smart_context_manager = providers.Singleton(
        SmartContextManager,
        reranker=None,  # Can be enhanced with a reranker later
        token_counter=None,  # Will use tiktoken by default
        max_tokens=config.performance.get('max_context_tokens', 4000),
    )

    # Context Loader (for loading session context and memory)
    context_loader = providers.Singleton(
        ContextLoader,
        store=session_memory_store,
        language_model=llm,  # Use shared LLM
        max_token_limit=config.memory.get('max_token_limit', 1600),
    )

    # Persistence Coordinator (for persisting session memory and business summaries)
    persistence_coordinator = providers.Singleton(
        PersistenceCoordinator,
        session_memory_store=session_memory_store,
        summary_store=summary_store,
        language_model=llm,  # Use shared LLM
        max_token_limit=config.memory.get('max_token_limit', 1600),
        rollup_every_n_turns=config.memory.get('rollup_every_n_turns', 10),
        keep_last_messages=config.memory.get('keep_last_messages', 4),
        compression_enabled=config.memory.get('compression_enabled', True),
        compression_threshold=config.memory.get('compression_threshold', 0.8),
        compression_target=config.memory.get('compression_target', 0.6),
        compression_keep_recent=config.memory.get('compression_keep_recent', 3),
    )

    # Telemetry Coordinator (centralized logging, metrics, and tracing)
    telemetry_coordinator = providers.Singleton(
        TelemetryCoordinator,
        performance_metrics=performance_metrics,
        langfuse_enabled=config.observability.get('langfuse_enabled', True),
        min_log_level=config.observability.get('min_log_level', 'INFO'),
    )

    # Final Context Engine Service
    context_engine_service = providers.Singleton(
        ContextEngineService,
        mcp_client=mcp.mcp_client,
        prompt_builder=prompt_builder,
        context_loader=context_loader,
        persistence_coordinator=persistence_coordinator,
        llm_model=llm,  # Use shared LLM (not from MCP!)
        telemetry=telemetry_coordinator,
        parallel_loader=parallel_context_loader,
        smart_context_manager=smart_context_manager,
    )

    # Cache Interceptor (wraps ContextEngineService with caching)
    cache_interceptor = providers.Singleton(
        CacheInterceptor,
        service=context_engine_service,
        semantic_cache=semantic_cache,
    )