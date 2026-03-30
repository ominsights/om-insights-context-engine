# context_engine/client/mcp/transport.py
"""
MCP Transport with persistent connection pooling.

Instead of opening a new SSE connection per request (200ms+ overhead),
this transport maintains a persistent connection that's opened once at
startup and reused across all requests.

Lifecycle:
- connect() called once during app startup (via lifespan handler)
- Each request uses `async with transport:` which is now a no-op (already connected)
- disconnect() called during app shutdown

Reconnection:
- If the connection drops mid-request, the transport auto-reconnects
- Reconnection is transparent to the MCPClient
"""
import asyncio
from typing import Mapping

from langchain_mcp_adapters.client import MultiServerMCPClient
from context_engine.client.mcp.interfaces.interfaces import MCPTransport
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("mcp-transport")


class MultiServerTransport(MCPTransport):
    """
    Persistent MCP transport with connection pooling.

    The transport maintains a single long-lived SSE connection to the MCP Server.
    `async with transport:` is a no-op when already connected — zero overhead per request.
    """

    def __init__(self, servers: Mapping[str, dict]) -> None:
        self._servers = servers
        self._client = MultiServerMCPClient(servers)
        self._connected = False
        self._lock = asyncio.Lock()

    async def connect(self) -> None:
        """
        Open persistent connection to MCP Server(s).
        Call once at app startup. Idempotent — safe to call multiple times.
        If a previous connection failed, creates a fresh client instance.
        """
        async with self._lock:
            if self._connected:
                logger.info("MCP transport already connected, skipping")
                return
            try:
                # Create fresh client if previous one might have stale state
                # (e.g., after __aexit__ marked _connected=False due to error)
                self._client = MultiServerMCPClient(self._servers)
                await self._client.__aenter__()
                self._connected = True
                logger.info("MCP transport connected (persistent pool)",
                            extra={"servers": list(self._servers.keys())})
            except Exception as e:
                logger.error(f"MCP transport connection failed: {e}")
                raise

    async def disconnect(self) -> None:
        """
        Close persistent connection. Call at app shutdown.
        """
        async with self._lock:
            if not self._connected:
                return
            try:
                await self._client.__aexit__(None, None, None)
                self._connected = False
                logger.info("MCP transport disconnected")
            except Exception as e:
                logger.warning(f"MCP transport disconnect error (non-fatal): {e}")
                self._connected = False

    async def _reconnect(self) -> None:
        """
        Reconnect after a dropped connection.
        Creates a fresh client instance to avoid stale state.
        """
        async with self._lock:
            logger.warning("MCP transport reconnecting...")
            try:
                # Try to cleanly close the old connection
                if self._connected:
                    try:
                        await self._client.__aexit__(None, None, None)
                    except Exception:
                        pass
                # Create fresh client and connect
                self._client = MultiServerMCPClient(self._servers)
                await self._client.__aenter__()
                self._connected = True
                logger.info("MCP transport reconnected successfully")
            except Exception as e:
                self._connected = False
                logger.error(f"MCP transport reconnection failed: {e}")
                raise

    async def __aenter__(self):
        """
        No-op when already connected (persistent pool).
        Auto-connects on first use if connect() wasn't called at startup.
        """
        if not self._connected:
            await self.connect()
        return self

    async def __aexit__(self, et, ev, tb):
        """
        No-op — connection stays open across requests.
        Only disconnect() (called at shutdown) actually closes it.

        If an error occurred (et is not None), check if it's a connection
        error and trigger reconnection for the next request.
        """
        if et is not None:
            # Connection might be broken — mark for reconnection
            logger.warning(f"MCP transport error during request: {et.__name__}: {ev}")
            self._connected = False

    @property
    def sessions(self) -> Mapping[str, any]:
        if not self._connected:
            raise RuntimeError("MCP transport not connected. Call connect() or use `async with transport:`")
        return self._client.sessions
