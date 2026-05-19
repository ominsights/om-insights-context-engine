"""LLM routing contracts.

Used by: DefaultLLMExecutor
Implemented by: DefaultModelSelector
Wired in: ModelRoutingContainer
"""

from typing import Any, Optional, Protocol, runtime_checkable

from context_engine.pipeline.executors.llm.models import ModelSelectionResult

__all__ = ["ModelSelectorProtocol"]


@runtime_checkable
class ModelSelectorProtocol(Protocol):
    """Selects the synthesis model and timeout for a request policy."""

    def select(self, policy: Optional[Any] = None) -> ModelSelectionResult:
        """Return the model selection for this request."""
        ...
