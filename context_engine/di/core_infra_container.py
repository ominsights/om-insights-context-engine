# context_engine/di/core_infra_container.py
"""
Core Infrastructure Container.

Provides base infrastructure that can be reused across feature containers:
- Configuration loading
- AWS clients (Redis, etc.)
- MongoDB adapter
- Session memory store
- LLM (shared)
- Telemetry
- Business summary store

This container is designed to be extended by feature-specific containers
(ContextEngineContainer, PivotContainer, AnalyticsContainer, etc.)

Architecture:
┌─────────────────────────────────────────────────────────────────────┐
│  CoreInfraContainer (Base Infrastructure)                           │
│  ├── config                                                         │
│  ├── core (SharedLayer AWS clients)                                 │
│  ├── mongo_adapter                                                  │
│  ├── session_memory_store                                           │
│  ├── summary_store                                                  │
│  ├── llm                                                            │
│  └── telemetry_coordinator                                          │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              │ extends
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│  ContextEngineContainer (Feature Container)                         │
│  ├── phases (pre_llm, llm, post_llm)                                │
│  ├── MCP client                                                     │
│  ├── caching                                                        │
│  └── context_engine_service                                         │
└─────────────────────────────────────────────────────────────────────┘
"""

import os
from typing import Any

from dependency_injector import containers, providers
from langchain_openai import ChatOpenAI

from context_engine.config.validator import ConfigValidator
from context_engine.exceptions.configuration import ConfigurationError
from context_engine.memory.business_memory.business_memory_store import BusinessSummaryStore
from context_engine.memory.session_memory.inmemory_session_memory_store import InMemorySessionMemoryStore
from context_engine.memory.session_memory.redis_session_memory_store import RedisSessionMemoryStore
from context_engine.metrics.performance_metrics import PerformanceMetrics
from context_engine.observability import TelemetryCoordinator
from context_engine.resources.resource_loader import ResourceLoader
from shared_layer.adapters.mongodb_adapter import MongoDBAdapter
from shared_layer.core_container import CoreContainer
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine")


# ═══════════════════════════════════════════════════════════════════════════
# PROVIDER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

def provide_async_redis_client(core):
    """Provide async Redis client from core container."""
    aws_clients_instance = core.aws_clients()
    return aws_clients_instance.async_redis_client


def provide_session_memory_store(core, config: dict):
    """
    Provide session memory store based on configuration.
    
    Uses in-memory store if configured, otherwise uses Redis.
    """
    session_mem_cfg = config.get("session_memory", {})

    if session_mem_cfg.get("use_inmemory_store", False):
        logger.info("Using InMemorySessionMemoryStore")
        return InMemorySessionMemoryStore(ttl_seconds=session_mem_cfg.get("ttl_seconds", 3600),
            max_messages=session_mem_cfg.get("max_messages", 40), )
    else:
        redis_client = core.aws_clients().redis_client
        logger.info("Using RedisSessionMemoryStore with shared Redis client")
        return RedisSessionMemoryStore(redis_client, ttl_seconds=session_mem_cfg.get("ttl_seconds", 86400),
            max_messages=session_mem_cfg.get("max_messages", 50), )


# ═══════════════════════════════════════════════════════════════════════════
# UTILITY FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

def get_config_value(container: containers.DeclarativeContainer, key_path: str, default: Any = None) -> Any:
    """Get a configuration value from a container using dot notation."""
    try:
        keys = key_path.split(".")
        value = container.config

        for key in keys:
            value = getattr(value, key)

        result = value() if callable(value) else value
        return result if result is not None else default
    except (AttributeError, KeyError, Exception):
        return default


def validate_core_configuration(container: containers.DeclarativeContainer) -> None:
    """
    Validate core infrastructure configuration.
    
    Only validates core infrastructure keys (mongo, llm, session_memory).
    MCP-specific validation is done in feature containers.
    """
    config_dict = {}

    try:
        config_dict = {'mongo': {'uri': container.config.mongo.uri(), 'db_name': container.config.mongo.db_name(),
            'collection_name': container.config.mongo.collection_name(), },
            'llm': {'model': container.config.llm.model(), 'temperature': container.config.llm.temperature(),
                'api_key': container.config.llm.api_key(), },
            'session_memory': {'use_inmemory_store': container.config.session_memory.use_inmemory_store(),
                'ttl_seconds': container.config.session_memory.get('ttl_seconds', 86400),
                'max_messages': container.config.session_memory.get('max_messages', 50), }}
    except Exception as e:
        raise ConfigurationError(f"Failed to extract configuration for validation: {str(e)}", details={"error": str(e)})

    # Validate only core required keys (not mcp.servers)
    core_required_keys = ["mongo.uri", "mongo.db_name", "mongo.collection_name", "llm.model", "llm.api_key", ]

    missing_keys = []
    for key_path in core_required_keys:
        value = ConfigValidator._get_nested_value(config_dict, key_path)
        if value is None or (isinstance(value, str) and not value.strip()):
            missing_keys.append(key_path)

    if missing_keys:
        raise ConfigurationError(f"Missing required core configuration keys: {', '.join(missing_keys)}",
            details={"missing_keys": missing_keys})

    logger.info("Core infrastructure configuration validated successfully")


# ═══════════════════════════════════════════════════════════════════════════
# CORE INFRASTRUCTURE CONTAINER
# ═══════════════════════════════════════════════════════════════════════════

class CoreInfraContainer(containers.DeclarativeContainer):
    """
    Core Infrastructure Container.
    
    Provides base infrastructure components that are shared across
    all feature containers. This container should be extended by
    feature-specific containers.
    
    Components:
    - config: YAML configuration
    - core: SharedLayer AWS clients (Redis, etc.)
    - mongo_adapter: MongoDB connection
    - session_memory_store: Redis or in-memory session storage
    - summary_store: Business summary storage (MongoDB)
    - static_resource_store: Static resources (MongoDB)
    - llm: Shared language model
    - async_redis_client: Async Redis for caching
    - performance_metrics: Metrics collection
    - telemetry_coordinator: Observability
    
    To extend:
        class MyFeatureContainer(CoreInfraContainer):
            # Add feature-specific providers
            my_service = providers.Singleton(MyService, llm=CoreInfraContainer.llm)
    """

    # ───────────────────────────────────────────────────────────────────────
    # CONFIGURATION
    # ───────────────────────────────────────────────────────────────────────

    config = providers.Configuration()
    config.from_yaml(os.path.join(os.path.dirname(__file__), '..', 'config', 'context_engine_config.yaml'))

    # ───────────────────────────────────────────────────────────────────────
    # SHARED LAYER (AWS Clients)
    # ───────────────────────────────────────────────────────────────────────

    core = providers.Container(CoreContainer)

    # ───────────────────────────────────────────────────────────────────────
    # DATA STORES
    # ───────────────────────────────────────────────────────────────────────

    # MongoDB Adapter
    mongo_adapter = providers.Singleton(MongoDBAdapter, mongo_uri=config.mongo.uri, db_name=config.mongo.db_name, )

    # Session Memory Store (Redis or InMemory)
    session_memory_store = providers.Singleton(provide_session_memory_store, core=core, config=config, )

    # Business Summaries Store
    summary_store = providers.Singleton(BusinessSummaryStore, repository=mongo_adapter,
        collection_name=config.mongo.collection_name, )

    # Static Resources Store
    static_resource_store = providers.Singleton(ResourceLoader, repository=mongo_adapter,
        collection_name="static_resources", )

    # ───────────────────────────────────────────────────────────────────────
    # ASYNC CLIENTS
    # ───────────────────────────────────────────────────────────────────────

    async_redis_client = providers.Singleton(provide_async_redis_client, core=core)

    # ───────────────────────────────────────────────────────────────────────
    # LANGUAGE MODEL (Shared)
    # ───────────────────────────────────────────────────────────────────────

    llm = providers.Singleton(ChatOpenAI, model=config.llm.model, temperature=config.llm.temperature,
        api_key=config.llm.api_key)

    # ───────────────────────────────────────────────────────────────────────
    # OBSERVABILITY
    # ───────────────────────────────────────────────────────────────────────

    performance_metrics = providers.Singleton(PerformanceMetrics, redis_client=async_redis_client,
        retention_hours=config.performance.metrics_retention_hours, )

    telemetry_coordinator = providers.Singleton(TelemetryCoordinator, performance_metrics=performance_metrics,
        langfuse_enabled=config.observability.langfuse_enabled, min_log_level=config.observability.min_log_level, )
