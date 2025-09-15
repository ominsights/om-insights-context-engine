# context_engine/di/context_engine_container.py
import os
from dependency_injector import containers, providers

from context_engine.client.mcp.message_builder import DefaultMessageBuilder
from context_engine.memory.session_memory.redis_session_memory_store import RedisSessionMemoryStore
from context_engine.memory.session_memory.inmemory_session_memory_store import InMemorySessionMemoryStore
from context_engine.resources.resource_loader import ResourceLoader
from context_engine.agents.agent_factory import AgentFactory
from context_engine.fusion.prompt_builder import PromptBuilder
from context_engine.memory.business_memory.business_memory_store import BusinessSummaryStore
from context_engine.service.context_engine_service import ContextEngineService
from shared_layer.aws.adapters.bedrock_adapter import BedrockEmbeddingAdapter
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


class ContextEngineContainer(containers.DeclarativeContainer):
    """Dependency Injection Container for Context Engine"""

    wiring_config = containers.WiringConfiguration(modules=["context_engine.client.handler"])

    # Load Configurations
    config = providers.Configuration()
    config.from_yaml(
        os.path.join(os.path.dirname(__file__), '..', 'config', 'context_engine_config.yaml')
    )

    # Core Shared Container (AWS clients, Logging, etc)
    core = providers.Container(CoreContainer)

    # Bedrock Adapter (LLM Embeddings, etc.)
    bedrock_adapter = providers.Singleton(
        BedrockEmbeddingAdapter,
        bedrock_client=core.aws_clients.provided.bedrock_client,
        config=config,
    )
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

    agent_factory = providers.Singleton(AgentFactory)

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
        bedrock_repository=bedrock_adapter,
        prompt_builder=prompt_builder,
        agent_factory=agent_factory,
        resource_loader=static_resource_store,
        session_memory_store=session_memory_store,
        summary_store=summary_store,
        llm_model=mcp.llm,
    )