"""Post-turn hook contracts.

Used by: DefaultPostLLMExecutor, CacheInterceptor
Implemented by: EvalEventWriter, future post-turn hooks
Wired in: AnswerQualityContainer, ConversationalQueryContainer, ContextEngineContainer
"""

from typing import Any, Dict, Protocol, runtime_checkable

__all__ = [
    "PostTurnHookProtocol",
]


@runtime_checkable
class PostTurnHookProtocol(Protocol):
    """Receives bounded post-turn events such as completed turns or served cache hits."""

    async def handle(self, *, event_name: str, payload: Dict[str, Any]) -> None:
        """Handle a post-turn event. Implementations must fail open."""
        ...
