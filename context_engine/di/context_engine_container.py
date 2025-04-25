import os

from dependency_injector import containers, providers

from context_engine.resources.resource_loader import ResourceLoader
from context_engine.agents.agent_factory import AgentFactory
from context_engine.client.mcp_client import MCPClient
from context_engine.fusion.prompt_builder import PromptBuilder
from context_engine.memory.business_memory_store import BusinessSummaryStore
from context_engine.memory.session_memory_store import SessionMemoryStore
from context_engine.service.context_engine_service import ContextEngineService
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

    # Prompt Builder (Prompt Orchestration Layer)
    prompt_builder = providers.Singleton(PromptBuilder)

    # Short-term Memory Store (Session Memory Management)
    session_memory_store = providers.Singleton(SessionMemoryStore)

    # Long-term Summary Store (AI Generated Summaries Store)
    # Add the missing summary_store provider
    summary_store = providers.Singleton(
        BusinessSummaryStore,
    )
    # Resource loader with the summary_store dependency
    resource_loader = providers.Singleton(
        ResourceLoader,
        summary_store=summary_store,
        # Add any other required parameters
    )
    agent_factory = providers.Singleton(AgentFactory)
    # MCP Client (used by service layer)
    mcp_client = providers.Singleton(
        MCPClient,
        mcp_server_path="http://localhost:8888/mcp",  # from YAML config
        timeout=60,
    )

    # Final Context Engine Service
    context_engine_service = providers.Singleton(
        ContextEngineService,
        mcp_client=mcp_client,  # Pass only client
        bedrock_repository=bedrock_adapter,
        prompt_builder=prompt_builder,
        agent_factory=agent_factory,
        resource_loader = resource_loader,
        session_memory_store=session_memory_store,
        summary_store=summary_store,
    )