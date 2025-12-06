# context_engine/di/context_engine_container.py
import os
from typing import Any, Dict
from dependency_injector import containers, providers

from context_engine.client.mcp.message_builder import DefaultMessageBuilder
from context_engine.memory.session_memory.redis_session_memory_store import RedisSessionMemoryStore
from context_engine.memory.session_memory.inmemory_session_memory_store import InMemorySessionMemoryStore
from context_engine.resources.resource_loader import ResourceLoader
from context_engine.fusion.prompt_builder import PromptBuilder
from context_engine.memory.business_memory.business_memory_store import BusinessSummaryStore
from context_engine.service.context_engine_service import ContextEngineService
from context_engine.config.validator import ConfigValidator
from context_engine.exceptions.configuration import ConfigurationError
from shared_layer.core_container import CoreContainer
from shared_layer.logging.logger import Logger
from shared_layer.adapters.mongodb_adapter import MongoDBAdapter
from context_engine.di.mcp_client_container import MCPClientContainer

logger = Logger()


def provide_session_memory_store(core, config: dict):
    session_mem_cfg = config.get("session_memory", {})
    if session_mem_cfg.get("use_inmemory_store", False):
        return InMemorySessionMemoryStore(ttl_seconds=3600, max_messages=40)
    else:
        r = core.aws_clients.provided.redis_client
        return RedisSessionMemoryStore(
            r,
            ttl_seconds=int(os.getenv("SESSION_TTL_SECONDS", "86400")),
            max_messages=50,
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
        summary_store=summary_store,
        repository=mongo_adapter,
        collection_name="static_resources",
    )

    # Mount the MCP subcontainer (fully pluggable)
    mcp = providers.Container(
        MCPClientContainer,
        config=config.mcp,
    )

    # --- Message builder (system/resources/summaries assembly) ---
    message_builder = providers.Singleton(DefaultMessageBuilder)

    # Prompt Builder
    prompt_builder = providers.Singleton(
        PromptBuilder,
        message_builder=message_builder,
    )

    # Final Context Engine Service
    context_engine_service = providers.Singleton(
        ContextEngineService,
        mcp_client=mcp.mcp_client,
        prompt_builder=prompt_builder,
        resource_loader=static_resource_store,
        session_memory_store=session_memory_store,
        summary_store=summary_store,
        llm_model=mcp.llm,
    )