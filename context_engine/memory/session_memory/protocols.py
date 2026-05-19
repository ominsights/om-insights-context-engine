"""Session-memory storage contracts.

Used by: RecipeRequestProcessor, CacheInterceptor, SessionMemoryLoadingStep
Implemented by: RedisSessionMemoryStore, InMemorySessionMemoryStore
Wired in: CoreInfraContainer
"""

from typing import Any, Optional, Protocol, runtime_checkable

__all__ = ["SessionMemoryStoreProtocol"]


@runtime_checkable
class SessionMemoryStoreProtocol(Protocol):
	"""Minimal session-memory store contract needed outside concrete memory modules."""

	def load_context(self, business_id: str, session_id: str, user_id: Optional[str] = None) -> Optional[Any]:
		"""Load last known session context, or None if not found/expired."""
		...

	def save_context(self, context: Any) -> None:
		"""Persist a session context."""
		...
