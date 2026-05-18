"""MCP Server transport with persistent protocol-native client sessions.

The Context Engine talks to MCP through the official Python SDK instead of a
LangChain adapter. CE still builds LangChain tools itself; the transport only
owns MCP sessions.

Lifecycle:
- connect() opens one initialized ClientSession per configured server.
- `async with transport:` is a cheap request guard and reconnects if needed.
- disconnect() closes all sessions during app shutdown.

Transport support:
- "http", "streamable_http", "streamable-http": Streamable HTTP at /mcp.
"""

from __future__ import annotations

import asyncio
from typing import Mapping

from mcp import ClientSession

from context_engine.integrations.mcp_server.protocols import MCPTransport
from context_engine.integrations.mcp_server.transport.session import ManagedMCPSession, normalize_transport
from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("mcp-transport")


class MultiServerTransport(MCPTransport):
	"""
	Persistent MCP transport.

	One initialized SDK ClientSession is maintained per server. Tool discovery
	and execution reuse those sessions, avoiding per-request connection setup.
	"""

	def __init__(self, servers: Mapping[str, dict]) -> None:
		self._server_configs=self._normalize_servers(servers)
		self._managed_sessions={
			name: ManagedMCPSession(name, config) for name, config in self._server_configs.items()
		}
		self._sessions: dict[str, ClientSession]={}
		self._connected=False
		self._lock=asyncio.Lock()

	async def connect(self) -> None:
		"""
		Open persistent sessions to MCP Server(s).

		Idempotent and safe to call during startup or the first request.
		"""
		async with self._lock:
			if self._connected and self._sessions:
				logger.info("MCP transport already connected, skipping")
				return

			await self._close_unlocked()
			try:
				for server_name, managed in self._managed_sessions.items():
					self._sessions[server_name]=await managed.connect()
				self._connected=True
				logger.info(
					"MCP transport connected",
					extra={
						"servers": list(self._sessions.keys()),
						"transports": {
							name: cfg.get("transport") for name, cfg in self._server_configs.items()
						},
					},
				)
			except Exception as e:
				await self._close_unlocked()
				logger.error(f"MCP transport connection failed: {e}")
				raise

	async def disconnect(self) -> None:
		"""Close all persistent MCP sessions."""
		async with self._lock:
			await self._close_unlocked()
			logger.info("MCP transport disconnected")

	async def _close_unlocked(self) -> None:
		for managed in self._managed_sessions.values():
			try:
				await managed.close()
			except Exception as e:
				logger.warning(
					f"MCP session close error (non-fatal): {e}",
					extra={"server": managed.server_name},
				)
		self._sessions={}
		self._connected=False

	async def __aenter__(self):
		if not self._connected or not self._sessions:
			await self.connect()
		return self

	async def __aexit__(self, et, ev, tb):
		"""
		Keep sessions open across requests.

		If a request raised while using MCP, mark disconnected so the next
		request reconnects with fresh SDK session state.
		"""
		if et is not None:
			logger.warning(f"MCP transport error during request: {et.__name__}: {ev}")
			async with self._lock:
				await self._close_unlocked()

	@property
	def sessions(self) -> Mapping[str, ClientSession]:
		if not self._connected or not self._sessions:
			raise RuntimeError("MCP transport not connected. Call connect() or use `async with transport:`")
		return self._sessions

	def _normalize_servers(self, servers: Mapping[str, dict]) -> dict[str, dict]:
		normalized={}
		for server_name, server_config in dict(servers or {}).items():
			config=dict(server_config or {})
			config["transport"]=normalize_transport(config.get("transport"))
			normalized[str(server_name)]=config
		return normalized
