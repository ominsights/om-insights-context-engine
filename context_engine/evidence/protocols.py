"""Evidence planning protocols.

Used by:
- CE MCP adapter before provider execution

Implemented by:
- ``ContractBoundEvidencePlanner``

Wired in:
- ``MCPServerAdapterContainer``
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from context_engine.evidence.models import EvidencePlan

__all__ = ["EvidencePlannerProtocol"]


@runtime_checkable
class EvidencePlannerProtocol(Protocol):
	"""Plans evidence provider calls from selected tools and trusted scope."""

	async def plan(
		self,
		*,
		query: str,
		tool_calls: list[dict],
		tools: list[Any],
		mcp_context: Any,
		deadline: float | None = None,
	) -> EvidencePlan:
		"""Return a validated evidence plan without fetching raw evidence."""
		...
