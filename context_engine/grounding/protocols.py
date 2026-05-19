"""Answer-grounding contracts.

Used by: AnswerGroundingStep and GroundingGuardExecutor
Implemented by: DefaultAnswerGroundingGuard, GroundingModeDeriver,
GroundingEvidenceExtractor
Wired in: AnswerQualityContainer
"""

from typing import TYPE_CHECKING, Any, Dict, Optional, Protocol, runtime_checkable

if TYPE_CHECKING:
    from context_engine.grounding.models import (
        GroundingEvaluationInput,
        GroundingGuardResult,
    )

__all__ = [
    "AnswerGroundingGuardProtocol",
    "GroundingEvidenceExtractorProtocol",
    "GroundingModeDeriverProtocol",
]


@runtime_checkable
class AnswerGroundingGuardProtocol(Protocol):
    """Evaluates the final answer against already-available grounding evidence."""

    async def evaluate(
        self, evaluation_input: "GroundingEvaluationInput"
    ) -> "GroundingGuardResult":
        """Return the deterministic grounding decision for a response."""
        ...


@runtime_checkable
class GroundingModeDeriverProtocol(Protocol):
    """Derives the request grounding mode from existing CE signals."""

    def derive(
        self, request: Any, context_strategy: Any = None, mcp_context: Any = None
    ) -> Any:
        """Return a GroundingMode-compatible value."""
        ...


@runtime_checkable
class GroundingEvidenceExtractorProtocol(Protocol):
    """Extracts a reusable evidence snapshot from tool messages or cached results."""

    def extract(
        self,
        tool_messages: Optional[Any] = None,
        tool_stage_summary: Optional[Dict[str, Any]] = None,
        request_filters: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Return a GroundingEvidenceSnapshot-compatible value."""
        ...
