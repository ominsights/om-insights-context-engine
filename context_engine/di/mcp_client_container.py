# context_engine/client/mcp/mcp_client_container.py
"""
MCP Client DI Container.

Simplified container - server handles tool filtering via get_available_tools.
"""
from dependency_injector import containers, providers

from context_engine.client.mcp.client import MCPClient
from context_engine.client.mcp.observability.tracer_adapter import StructuredLogTracer
from context_engine.client.mcp.postprocessors import AOSSThresholdFilter
from context_engine.client.mcp.tool_executor import DefaultToolExecutor
from context_engine.client.mcp.tool_loader import MCPToolLoader
from context_engine.client.mcp.tool_selector import LLMToolSelector
from context_engine.cache.mcp_tool_cache import MCPToolCache
from context_engine.client.mcp.transport import MultiServerTransport


class MCPClientContainer(containers.DeclarativeContainer):
    """
    MCP Client DI container.
    
    Simple setup - MCP server handles tool filtering.
    Client just loads tools, selects via LLM, and executes.
    """

    wiring_config = containers.WiringConfiguration()

    # Sub-config for MCP client
    config = providers.Configuration()

    # --- Transport (MCP servers) ---
    transport = providers.Singleton(MultiServerTransport, servers=config.servers, )

    # --- LLM (provided by parent container) ---
    shared_llm = providers.Dependency()

    # --- Tool cache (provided by parent container) ---
    tool_cache = providers.Dependency()

    # --- Tool loader ---
    tool_loader = providers.Singleton(MCPToolLoader, transport=transport)

    # --- Tool selector (LLM-based) ---
    tool_selector = providers.Singleton(LLMToolSelector, language_model=shared_llm,
        max_history_messages=config.tool_selection.get('max_history_messages', 6),
        include_summary=config.tool_selection.get('include_summary', True))

    # --- Tool executor ---
    tool_executor = providers.Singleton(DefaultToolExecutor, tool_cache=tool_cache)

    # --- Post-processors ---
    postprocessors = providers.List(
        providers.Singleton(AOSSThresholdFilter, threshold=config.postprocessing.aoss_threshold.as_float()))

    # --- Tracing ---
    tracer = providers.Singleton(StructuredLogTracer)

    # --- MCP Client ---
    mcp_client = providers.Singleton(MCPClient, transport=transport, language_model_client=shared_llm,
        tool_loader=tool_loader, tool_selector=tool_selector, tool_executor=tool_executor,
        postprocessors=postprocessors, tracer=tracer, timeout=config.timeout.as_int(), )
