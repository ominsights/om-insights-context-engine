"""Post-turn memory persistence contracts.

Used by: DefaultPostLLMExecutor
Implemented by: PersistenceCoordinator
Wired in: PostTurnContainer
"""

from typing import Any, Dict, Literal, Optional, Protocol, runtime_checkable

__all__ = ["PersistenceCoordinatorProtocol"]


@runtime_checkable
class PersistenceCoordinatorProtocol(Protocol):
    """Coordinates persistence of session and business data."""

    async def persist_turn_async(
        self,
        *,
        business_id: str,
        session_id: str,
        user_id: Optional[str] = None,
        user_query: str,
        ai_response: str,
        langchain_memory: Any,
        mcp_context: Any,
        session_context: Optional[Any] = None,
        mode: Literal["full", "essential"] = "full",
    ) -> Dict[str, Any]:
        """Persist turn data to storage."""
        ...
