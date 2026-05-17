"""CE-facing MCP client contracts.

Used by: DefaultPreLLMPhase
Implemented by: MCPClient
Wired in: MCPClientContainer
"""

from typing import Any, Protocol, runtime_checkable

__all__ = ["ToolExecutorProtocol"]


@runtime_checkable
class ToolExecutorProtocol(Protocol):
	"""Executes MCP tools based on context."""

	async def run_tools_async(self, mcp_context: Any) -> Any:
		"""Execute tools and return results."""
		...
