# context_engine/client/mcp/transport.py
from typing import Mapping
from langchain_mcp_adapters.client import MultiServerMCPClient
from context_engine.client.mcp.interfaces.interfaces import MCPTransport

class MultiServerTransport(MCPTransport):
    def __init__(self, servers: Mapping[str, dict]) -> None:
        self._client = MultiServerMCPClient(servers)

    async def __aenter__(self):
        await self._client.__aenter__()
        return self

    async def __aexit__(self, et, ev, tb):
        await self._client.__aexit__(et, ev, tb)

    @property
    def sessions(self) -> Mapping[str, any]:
        return self._client.sessions