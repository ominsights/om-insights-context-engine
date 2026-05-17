"""Post-turn hook and KB usage contracts.

Used by: DefaultPostLLMPhase, CacheInterceptor
Implemented by: KBContextLoader, EvalEventWriter, future post-turn hooks
Wired in: PostTurnContainer, AnswerQualityContainer, ContextEngineContainer
"""

from typing import Any, Dict, List, Protocol, runtime_checkable

__all__ = [
	"KBUsageTrackerProtocol",
	"PostTurnHookProtocol",
]


@runtime_checkable
class KBUsageTrackerProtocol(Protocol):
	"""Tracks business-owned Knowledge Base usage after CE has used entries."""

	async def track_kb_usage(self, business_id: str, entry_ids: List[str]) -> None:
		"""Record post-LLM usage for KB entries owned by the given business."""
		...


@runtime_checkable
class PostTurnHookProtocol(Protocol):
	"""Receives bounded post-turn events such as completed turns or served cache hits."""

	async def handle(self, *, event_name: str, payload: Dict[str, Any]) -> None:
		"""Handle a post-turn event. Implementations must fail open."""
		...
