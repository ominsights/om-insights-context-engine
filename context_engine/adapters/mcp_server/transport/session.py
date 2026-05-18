"""Single MCP Server session lifecycle management."""

from __future__ import annotations

from contextlib import AsyncExitStack
from typing import Any, Mapping
from urllib.parse import urlsplit, urlunsplit

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client


class ManagedMCPSession:
	"""Owns the async context stack for one MCP server session."""

	def __init__(self, server_name: str, config: Mapping[str, Any]) -> None:
		self.server_name = server_name
		self.config = dict(config)
		self.session: ClientSession | None = None
		self._stack: AsyncExitStack | None = None

	@property
	def transport(self) -> str:
		return normalize_transport(self.config.get("transport"))

	@property
	def url(self) -> str:
		url = self.config.get("url")
		if not isinstance(url, str) or not url.strip():
			raise ValueError(f"MCP server '{self.server_name}' is missing required URL")
		normalized = url.strip()
		if self.transport == "streamable_http":
			parts = urlsplit(normalized)
			path = (parts.path or "").strip()
			if path in {"", "/"}:
				normalized = urlunsplit((parts.scheme, parts.netloc, "/mcp", parts.query, parts.fragment))
		return normalized

	async def connect(self) -> ClientSession:
		if self.session is not None:
			return self.session

		stack = AsyncExitStack()
		try:
			transport = self.transport
			headers = self._headers()
			timeout = self._float_config("timeout_seconds", "timeout", default=30.0)
			read_timeout = self._float_config("read_timeout_seconds", default=300.0)

			if transport != "streamable_http":
				raise ValueError(f"MCP server '{self.server_name}' uses unsupported transport '{transport}'")

			read_stream, write_stream, _get_session_id = await stack.enter_async_context(
				streamablehttp_client(
					self.url,
					headers=headers,
					timeout=timeout,
					sse_read_timeout=read_timeout,
					terminate_on_close=self._bool_config("terminate_on_close", default=True),
				)
			)

			session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
			await session.initialize()
			self._stack = stack
			self.session = session
			return session
		except Exception:
			await stack.aclose()
			self.session = None
			self._stack = None
			raise

	async def close(self) -> None:
		stack = self._stack
		self.session = None
		self._stack = None
		if stack is not None:
			await stack.aclose()

	def _headers(self) -> dict[str, str] | None:
		raw_headers = self.config.get("headers")
		if not raw_headers:
			return None
		if not isinstance(raw_headers, Mapping):
			raise ValueError(f"MCP server '{self.server_name}' headers must be a mapping")
		return {str(k): str(v) for k, v in raw_headers.items() if v is not None}

	def _float_config(self, *keys: str, default: float) -> float:
		for key in keys:
			value = self.config.get(key)
			if value is not None:
				try:
					return float(value)
				except (TypeError, ValueError) as exc:
					raise ValueError(
						f"MCP server '{self.server_name}' config '{key}' must be numeric"
					) from exc
		return default

	def _bool_config(self, key: str, *, default: bool) -> bool:
		value = self.config.get(key)
		if value is None:
			return default
		if isinstance(value, bool):
			return value
		if isinstance(value, str):
			return value.strip().lower() in {"1", "true", "yes", "on"}
		return bool(value)


def normalize_transport(value: Any) -> str:
	"""Normalize supported MCP Server transport labels."""
	transport = str(value or "http").strip().lower().replace("-", "_")
	if transport in {"streamable_http", "http"}:
		return "streamable_http"
	raise ValueError(
		f"Unsupported MCP transport '{value}'. Supported transports: http, streamable_http, streamable-http"
	)
