"""MCP Server adapter contracts.

Used by:
- Pipeline tool-execution steps through ``ToolExecutorProtocol``
- MCP Server adapter internals through the lower-level loader/selector/executor contracts

Implemented by:
- ``MCPServerToolStageAdapter`` and its dependency objects in ``adapters/mcp_server``

Wired in:
- ``MCPServerAdapterContainer``
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Protocol, runtime_checkable

from langchain_core.messages import BaseMessage
from langchain_core.tools import BaseTool

from context_engine.adapters.mcp_server.models import BusinessContext
from context_engine.evidence.protocols import EvidencePlannerProtocol

__all__ = [
	"LLMClient",
	"MCPTransport",
	"PostProcessor",
	"ToolExecutor",
	"ToolExecutorProtocol",
	"EvidencePlannerProtocol",
	"ToolLoader",
	"ToolSelector",
	"Tracer",
]


@runtime_checkable
class ToolExecutorProtocol(Protocol):
	"""Executes MCP tools based on context."""

	async def run_tools_async(self, mcp_context: Any) -> Any:
		"""Execute tools and return results."""
		...


class ToolLoader(Protocol):
	"""Loads available MCP Server tools for one immutable business context."""

	async def load(self, context: BusinessContext, *, use_cache: bool = True) -> List[BaseTool]:
		"""Return LangChain wrappers for MCP Server tools."""
		...


class ToolSelector(Protocol):
	"""Selects tool calls for a user query."""

	async def select_tool(self, user_query: str, tools: List[BaseTool], **kwargs: Any) -> Dict[str, Any]:
		"""Return an LLM selection message and LangChain-style tool calls."""
		...


class ToolExecutor(Protocol):
	"""Executes prepared MCP tool calls."""

	async def execute(
		self,
		calls: List[Dict[str, Any]],
		tools: List[BaseTool],
		**kwargs: Any,
	) -> List[BaseMessage]:
		"""Return tool messages in the same order as the requested calls."""
		...


class PostProcessor(Protocol):
	"""Transforms MCP tool result messages before prompt assembly."""

	def process_tool_messages(self, messages: List[BaseMessage]) -> List[BaseMessage]:
		"""Return processed tool result messages."""
		...


class Tracer(Protocol):
	"""MCP tool-stage tracing sink."""

	def start(self, name: str, **kwargs: Any) -> Any:
		"""Start a trace span."""
		...

	def update(self, **kwargs: Any) -> None:
		"""Update the active trace span."""
		...

	def flush(self) -> None:
		"""Flush pending trace data."""
		...


class LLMClient(Protocol):
	"""LLM client used by MCP tool selection and retrieval recovery."""

	async def ainvoke(self, messages: List[BaseMessage], **kwargs: Any) -> Any:
		"""Invoke the LLM asynchronously."""
		...


class MCPTransport(Protocol):
	"""Protocol-native transport to MCP Server sessions."""

	async def __aenter__(self) -> Any:
		"""Open or reuse MCP Server sessions."""
		...

	async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
		"""Handle request-scope transport exit."""
		...

	async def disconnect(self) -> None:
		"""Close all persistent sessions."""
		...

	@property
	def sessions(self) -> Mapping[str, Any]:
		"""Return connected MCP Server sessions by server name."""
		...
