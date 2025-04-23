import os

from dependency_injector import containers, providers

from context_engine.retrievers.resource_loader import ResourceLoader
from context_engine.client.mcp_client import MCPClient
from context_engine.fusion.prompt_builder import PromptBuilder
from context_engine.memory.business_memory_store import BusinessSummaryStore
from context_engine.memory.session_memory_store import SessionMemoryStore
from context_engine.service.context_engine_service import ContextEngineService
from context_engine.service.retriever_factory import RetrieverFactory
from shared_layer.aws.adapters.bedrock_adapter import BedrockEmbeddingAdapter
from shared_layer.core_container import CoreContainer
from shared_layer.logging.logger import Logger

logger = Logger()

class ContextEngineContainer(containers.DeclarativeContainer):
    """Dependency Injection Container for Context Engine"""

    wiring_config = containers.WiringConfiguration(modules=["context_engine.client.handler"])

    # Load Configurations
    config = providers.Configuration()
    config.from_yaml(
        os.path.join(os.path.dirname(__file__), '..', '..', 'config', 'context_engine_config.yaml')
    )

    # Core Shared Container (AWS clients, Logging, etc)
    core = providers.Container(CoreContainer)

    # Bedrock Adapter (LLM Client)
    bedrock_adapter = providers.Singleton(
        BedrockEmbeddingAdapter,
        bedrock_client=core.aws_clients.provided.bedrock_client,
        config=config,
    )


    # Retriever Factory (Tool Resolver)
    retriever_factory = providers.Singleton(
        RetrieverFactory
    )


    # Prompt Builder (Prompt Orchestration Layer)
    prompt_builder = providers.Singleton(PromptBuilder)

    # Short-term Memory Store (Session Memory Management)
    session_memory_store = providers.Singleton(SessionMemoryStore)

    # Long-term Summary Store (AI Generated Summaries Store)
    summary_store = providers.Singleton(BusinessSummaryStore)

    resource_loader = providers.Singleton(ResourceLoader)
    # MCP Client (used by service layer)
    mcp_client = providers.Singleton(
        MCPClient,
        mcp_server_path=config["mcp_server_url"],  # from YAML config
        timeout=60,
    )

    # Final Context Engine Service
    context_engine_service = providers.Singleton(
        ContextEngineService,
        mcp_client=mcp_client,  # Pass only client
        retriever_factory=retriever_factory,
        bedrock_repository=bedrock_adapter,
        prompt_builder=prompt_builder,
        session_memory_store=session_memory_store,
        summary_store=summary_store,
    )