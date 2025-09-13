# context_engine/client/mcp/mcp_client_container.py
from dependency_injector import containers, providers

# LLM + memory
from langchain_openai import ChatOpenAI  # swap with Bedrock wrapper later

# Our pluggable MCP pieces
from context_engine.client.mcp.transport import MultiServerTransport
from context_engine.client.mcp.tool_loader import MCPToolLoader
from context_engine.client.mcp.tool_selector import LLMToolSelector
from context_engine.client.mcp.tool_executor import DefaultToolExecutor
from context_engine.client.mcp.message_builder import DefaultMessageBuilder
from context_engine.client.mcp.postprocessors import AOSSThresholdFilter
from context_engine.client.mcp.observability.tracer_adapter import LangfuseTracer
from context_engine.client.mcp.client import MCPClient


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

    # --- Tool loader / selector / executor ---
    tool_loader   = providers.Singleton(MCPToolLoader, transport=transport)
    tool_selector = providers.Singleton(LLMToolSelector, llm=llm)
    tool_executor = providers.Singleton(DefaultToolExecutor)

    # --- Message builder (system/resources/summaries assembly) ---
    message_builder = providers.Singleton(DefaultMessageBuilder)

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
        llm=llm,
        tool_loader=tool_loader,
        tool_selector=tool_selector,
        tool_executor=tool_executor,
        message_builder=message_builder,
        postprocessors=postprocessors,
        tracer=tracer,
        timeout=config.timeout.as_int(),
    )