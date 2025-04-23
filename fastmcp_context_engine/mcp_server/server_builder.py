from mcp.server import Server
from mcp.server.fastmcp import FastMCP

from fastmcp_context_engine.service.retriever_factory import RetrieverFactory
from fastmcp_context_engine.mcp_server.retriever import sales_retriever
from fastmcp_context_engine.mcp_server.tools import sales_tools
from shared_layer.logging.logger import Logger

logger = Logger()

class MCPServerBuilder:
    """
    OmniInsights - MCP Server Builder
    ------------------------------------------------------
    Core MCP Server creation logic.

    Responsibilities:
    - Register all retrievers (data fetchers)
    - Register all tools (actions for LLM / agents)
    - Follow clean DI principles
    """

    def __init__(self, retriever_factory: RetrieverFactory):
        """
        Pass Retriever Factory from DI layer for dynamic retriever creation.
        """
        self.retriever_factory = retriever_factory

    def build_server(self) -> FastMCP:
        """
        Build & return the ready-to-run FastMCP Server.
        """
        mcp = FastMCP(name="OmInsights MCP Server")

        # Register All Retrievers (per domain)
        sales_retriever.register_retrievers(
            mcp=mcp,
            retriever_factory=self.retriever_factory
        )

        # Register All Tools (per domain)
        sales_tools.register_tools(
            mcp=mcp,
            retriever_factory=self.retriever_factory
        )

        @mcp.prompt()
        def my_prompt(user_input: str) -> list[dict]:
            return [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": f"User said: {user_input}"}
            ]
        # Add future tools here similarly.
        return mcp