# context_engine/client/mcp/mcp_client_container.py
from dependency_injector import containers, providers

from context_engine.client.mcp.client import MCPClient
from context_engine.client.mcp.observability.tracer_adapter import StructuredLogTracer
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

    # --- LLM (provided by parent container) ---
    # This is a dependency injected from the main container
    # The parent container creates a single shared LLM instance
    shared_llm = providers.Dependency()

    # --- Tool cache (optional, can be None if not configured) ---
    # Note: This will be provided by the parent container
    tool_cache = providers.Dependency()

    # --- Tool loader / selector / executor ---
    tool_loader = providers.Singleton(MCPToolLoader, transport=transport)
    
    # Enhanced tool selector with conversation context awareness
    # Uses shared LLM from parent container
    tool_selector = providers.Singleton(
        LLMToolSelector,
        language_model=shared_llm,
        max_history_messages=config.tool_selection.get('max_history_messages', 6),
        include_summary=config.tool_selection.get('include_summary', True)
    )
    
    tool_executor = providers.Singleton(DefaultToolExecutor, tool_cache=tool_cache)


    # --- Post-processors (optional chain) ---
    # You can add/remove or parametrize from config
    postprocessors = providers.List(
        providers.Singleton(AOSSThresholdFilter, threshold=config.postprocessing.aoss_threshold.as_float())
    )

    # --- Tracing (StructuredLogTracer using centralized logging framework) ---
    tracer = providers.Singleton(StructuredLogTracer)

    # --- Orchestrator (final MCP client) ---
    # Uses shared LLM from parent container
    mcp_client = providers.Singleton(
        MCPClient,
        transport=transport,
        language_model_client=shared_llm,
        tool_loader=tool_loader,
        tool_selector=tool_selector,
        tool_executor=tool_executor,
        postprocessors=postprocessors,
        tracer=tracer,
        timeout=config.timeout.as_int(),
    )