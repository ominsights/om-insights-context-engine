# context_engine/client/mcp/transport.py
"""
MCP transport with persistent protocol-native client sessions.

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
from contextlib import AsyncExitStack
from typing import Any, Mapping
from urllib.parse import urlsplit, urlunsplit

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from context_engine.client.mcp.interfaces.interfaces import MCPTransport
from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("mcp-transport")


class _ManagedMCPSession:
	"""Owns the async context stack for one MCP server session."""

	def __init__(self, server_name: str, config: Mapping[str, Any]) -> None:
		self.server_name=server_name
		self.config=dict(config)
		self.session: ClientSession | None=None
		self._stack: AsyncExitStack | None=None

	@property
	def transport(self) -> str:
		return _normalize_transport(self.config.get("transport"))

	@property
	def url(self) -> str:
		url=self.config.get("url")
		if not isinstance(url, str) or not url.strip():
			raise ValueError(f"MCP server '{self.server_name}' is missing required URL")
		normalized=url.strip()
		if self.transport == "streamable_http":
			parts=urlsplit(normalized)
			path=(parts.path or "").strip()
			if path in {"", "/"}:
				normalized=urlunsplit((parts.scheme, parts.netloc, "/mcp", parts.query, parts.fragment))
		return normalized

	async def connect(self) -> ClientSession:
		if self.session is not None:
			return self.session

		stack=AsyncExitStack()
		try:
			transport=self.transport
			headers=self._headers()
			timeout=self._float_config("timeout_seconds", "timeout", default=30.0)
			read_timeout=self._float_config("read_timeout_seconds", default=300.0)

			if transport != "streamable_http":
				raise ValueError(f"MCP server '{self.server_name}' uses unsupported transport '{transport}'")

			read_stream, write_stream, _get_session_id=await stack.enter_async_context(
				streamablehttp_client(
					self.url,
					headers=headers,
					timeout=timeout,
					sse_read_timeout=read_timeout,
					terminate_on_close=self._bool_config("terminate_on_close", default=True),
				)
			)

			session=await stack.enter_async_context(ClientSession(read_stream, write_stream))
			await session.initialize()
			self._stack=stack
			self.session=session
			return session
		except Exception:
			await stack.aclose()
			self.session=None
			self._stack=None
			raise

	async def close(self) -> None:
		stack=self._stack
		self.session=None
		self._stack=None
		if stack is not None:
			await stack.aclose()

	def _headers(self) -> dict[str, str] | None:
		raw_headers=self.config.get("headers")
		if not raw_headers:
			return None
		if not isinstance(raw_headers, Mapping):
			raise ValueError(f"MCP server '{self.server_name}' headers must be a mapping")
		return {str(k): str(v) for k, v in raw_headers.items() if v is not None}

	def _float_config(self, *keys: str, default: float) -> float:
		for key in keys:
			value=self.config.get(key)
			if value is not None:
				try:
					return float(value)
				except (TypeError, ValueError) as exc:
					raise ValueError(
						f"MCP server '{self.server_name}' config '{key}' must be numeric"
					) from exc
		return default

	def _bool_config(self, key: str, *, default: bool) -> bool:
		value=self.config.get(key)
		if value is None:
			return default
		if isinstance(value, bool):
			return value
		if isinstance(value, str):
			return value.strip().lower() in {"1", "true", "yes", "on"}
		return bool(value)


class MultiServerTransport(MCPTransport):
	"""
	Persistent MCP transport.

	One initialized SDK ClientSession is maintained per server. Tool discovery
	and execution reuse those sessions, avoiding per-request connection setup.
	"""

	def __init__(self, servers: Mapping[str, dict]) -> None:
		self._server_configs=self._normalize_servers(servers)
		self._managed_sessions={
			name: _ManagedMCPSession(name, config) for name, config in self._server_configs.items()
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
			config["transport"]=_normalize_transport(config.get("transport"))
			normalized[str(server_name)]=config
		return normalized


def _normalize_transport(value: Any) -> str:
	transport=str(value or "http").strip().lower().replace("-", "_")
	if transport in {"streamable_http", "http"}:
		return "streamable_http"
	raise ValueError(
		f"Unsupported MCP transport '{value}'. Supported transports: http, streamable_http, streamable-http"
	)
