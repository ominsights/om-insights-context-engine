# context_engine/client/mcp/tool_loader.py
from typing import List
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.tools import load_mcp_tools

from context_engine.client.mcp.interfaces.interfaces import ToolLoader, MCPTransport


class MCPToolLoader(ToolLoader):
    def __init__(self, transport: MCPTransport) -> None:
        self.transport = transport

    async def load(self) -> List[BaseTool]:
        tools: List[BaseTool] = []
        for _, session in self.transport.sessions.items():
            session_tools = await load_mcp_tools(session)
            tools.extend(t for t in session_tools if isinstance(t, BaseTool))
        # Optional: trim descriptions here if you like
        return tools