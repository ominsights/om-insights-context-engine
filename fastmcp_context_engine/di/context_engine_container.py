from dependency_injector import containers, providers
import os

from fastmcp_context_engine.client.mcp_client import MCPClient
from fastmcp_context_engine.mcp_server.server_builder import MCPServerBuilder
from fastmcp_context_engine.memory.business_memory_store import BusinessSummaryStore
from fastmcp_context_engine.memory.session_memory_store import SessionMemoryStore
from fastmcp_context_engine.service.agents.planner_agent import PlannerAgent
from fastmcp_context_engine.service.agents.adk_agents.adk_sales_agent import AdkSalesAgent
from fastmcp_context_engine.service.context_engine_service import ContextEngineService
from fastmcp_context_engine.fusion.prompt_builder import PromptBuilder
from fastmcp_context_engine.service.retriever_factory import RetrieverFactory

from shared_layer.aws.adapters.bedrock_adapter import BedrockEmbeddingAdapter
from shared_layer.core_container import CoreContainer
from shared_layer.logging.logger import Logger

logger = Logger()

class ContextEngineContainer(containers.DeclarativeContainer):
    """Dependency Injection Container for Context Engine"""

    wiring_config = containers.WiringConfiguration(modules=["fastmcp_context_engine.client.handler"])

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

    # ADK Agent (Sales Domain Specific Agent)
    adk_sales_agent = providers.Singleton(AdkSalesAgent)

    # Retriever Factory (Tool Resolver)
    retriever_factory = providers.Singleton(
        RetrieverFactory,
        adk_sales_agent=adk_sales_agent,
    )

    # Planner Agent (Intent, Tool & Entity Detector)
    planner_agent = providers.Singleton(PlannerAgent)

    # Prompt Builder (Prompt Orchestration Layer)
    prompt_builder = providers.Singleton(PromptBuilder)

    # Short-term Memory Store (Session Memory Management)
    session_memory_store = providers.Singleton(SessionMemoryStore)

    # Long-term Summary Store (AI Generated Summaries Store)
    summary_store = providers.Singleton(BusinessSummaryStore)

    # mcp_server_builder = providers.Singleton(
    #     MCPServerBuilder,
    #     retriever_factory=retriever_factory,
    # )
    #
    # mcp_server = providers.Singleton(
    #     lambda builder: builder.build_server(),
    #     builder=mcp_server_builder,
    # )

    # MCP Client (used by service layer)
    mcp_client = providers.Singleton(
        MCPClient,
        mcp_server_path="/Users/yaswanthmuppala/Desktop/Om-insights-backend/fastmcp_context_engine/mcp_server/app.py",  # from YAML config
        timeout=60,
    )

    # Final Context Engine Service
    context_engine_service = providers.Singleton(
        ContextEngineService,
        mcp_client=mcp_client,  # Pass only client
        retriever_factory=retriever_factory,
        bedrock_repository=bedrock_adapter,
        planner_agent=planner_agent,
        prompt_builder=prompt_builder,
        session_memory_store=session_memory_store,
        summary_store=summary_store,
    )