"""Context Engine service facade contracts.

Used by: CacheInterceptor
Implemented by: ContextEngineService
Wired in: ContextEngineContainer
"""

from typing import Any, Optional, Protocol, runtime_checkable

__all__ = ["ContextEngineRequestProcessorProtocol"]


@runtime_checkable
class ContextEngineRequestProcessorProtocol(Protocol):
	"""Minimal request processor contract for wrappers such as cache interception."""

	async def process_request(self, request: Any, trace_id: Optional[str] = None) -> Any:
		"""Process a CE request and return an internal response bundle."""
		...
