"""Evaluation event storage contracts.

Used by: EvalEventWriter
Implemented by: MongoEvalEventStore
Wired in: AnswerQualityContainer
"""

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
	from context_engine.grounding.evaluation.models import EvalEvent

__all__ = ["EvalEventStoreProtocol"]


@runtime_checkable
class EvalEventStoreProtocol(Protocol):
	"""Stores versioned evaluation events outside the response path."""

	async def write_event(self, event: "EvalEvent") -> bool:
		"""Persist an eval event. Implementations must fail open."""
		...
