"""Context-loading contracts.

Used by: recipe-owned Pre-LLM profiles
Implemented by: ContextLoader, ParallelContextLoader
Wired in: ContextLoadingContainer
"""

from typing import Any, Optional, Protocol, Tuple, runtime_checkable

__all__ = [
	"ContextLoaderProtocol",
	"ParallelLoaderProtocol",
]


@runtime_checkable
class ContextLoaderProtocol(Protocol):
	"""Loads session context from storage."""

	store: Any
	language_model: Any

	async def load_session_context(
		self,
		*,
		business_id: str,
		session_id: str,
		user_id: Optional[str] = None,
		data_type: str = "general",
	) -> Tuple[Any, Optional[Any]]:
		"""Load session memory and context."""
		...


@runtime_checkable
class ParallelLoaderProtocol(Protocol):
	"""Loads optional pre-LLM business/context resources."""

	async def load_all(self, *, request: Any, context_needs: Optional[Any] = None) -> Any:
		"""Load all business resources."""
		...

	async def load_kb_context(self, *, request: Any, context_needs: Optional[Any] = None) -> Any:
		"""Load Knowledge Base context for this request."""
		...

	async def load_cross_session_context(self, *, request: Any, context_needs: Optional[Any] = None) -> Any:
		"""Load cross-session context for this request."""
		...
