# context_engine/client/mcp/mcp_client_container.py
from dependency_injector import containers, providers
# LLM + memory
from langchain_openai import ChatOpenAI  # swap with Bedrock wrapper later

from context_engine.client.mcp.client import MCPClient
from context_engine.client.mcp.observability.tracer_adapter import LangfuseTracer
from context_engine.client.mcp.postprocessors import AOSSThresholdFilter
from context_engine.client.mcp.tool_executor import DefaultToolExecutor
from context_engine.client.mcp.tool_loader import MCPToolLoader
from context_engine.client.mcp.tool_selector import LLMToolSelector
from context_engine.cache.mcp_tool_cache import MCPToolCache
# Our pluggable MCP pieces
from context_engine.client.mcp.transport import MultiServerTransport


class MCPClientContainer(containers.DeclarativeContainer):
    """Pluggable MCP Client DI container."""

    wiring_config = containers.WiringConfiguration()

    # Sub-config only for MCP client
    config = providers.Configuration()

    # --- Transport (MCP servers) ---
    transport = providers.Singleton(
        MultiServerTransport,
        servers=config.servers,   # e.g., {"default": {"url": "...", "transport": "sse"}}
    )

    # --- LLM (swap here: OpenAI/Bedrock/etc.) ---
    #TODO: config driven based on your needs
    llm = providers.Singleton(
        ChatOpenAI,
        model=config.llm.model,
        temperature=config.llm.temperature.as_int(),  # or .as_float()
        api_key=config.llm.api_key
    )

    # --- Tool cache (optional, can be None if not configured) ---
    # Note: This will be provided by the parent container
    tool_cache = providers.Dependency()

    # --- Tool loader / selector / executor ---
    tool_loader = providers.Singleton(MCPToolLoader, transport=transport)
    
    # Enhanced tool selector with conversation context awareness
    # Configurable parameters for context window and summary inclusion
    tool_selector = providers.Singleton(
        LLMToolSelector,
        language_model=llm,
        max_history_messages=config.tool_selection.get('max_history_messages', 6),
        include_summary=config.tool_selection.get('include_summary', True)
    )
    
    tool_executor = providers.Singleton(DefaultToolExecutor, tool_cache=tool_cache)


    # --- Post-processors (optional chain) ---
    # You can add/remove or parametrize from config
    postprocessors = providers.List(
        providers.Singleton(AOSSThresholdFilter, threshold=config.postprocessing.aoss_threshold.as_float())
    )

    # --- Tracing (Langfuse adapter; swap with OTel later) ---
    tracer = providers.Singleton(LangfuseTracer)

    # --- Orchestrator (final MCP client) ---
    mcp_client = providers.Singleton(
        MCPClient,
        transport=transport,
        language_model_client=llm,
        tool_loader=tool_loader,
        tool_selector=tool_selector,
        tool_executor=tool_executor,
        postprocessors=postprocessors,
        tracer=tracer,
        timeout=config.timeout.as_int(),
    )