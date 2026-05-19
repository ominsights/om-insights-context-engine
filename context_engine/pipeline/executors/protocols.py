"""Top-level Context Engine executor contracts.

Used by: named pipeline recipes and universal pipeline steps
Implemented by: DefaultLLMExecutor, DefaultPostLLMExecutor, DefaultKBRefinementExecutor
Wired in: ConversationalQueryContainer
"""

from typing import Any, List, Optional, Protocol, TYPE_CHECKING, runtime_checkable

from langchain_core.messages import BaseMessage

if TYPE_CHECKING:
    from context_engine.models.phase_results import LLMResult, PreLLMResult

__all__ = [
    "KBRefinementExecutorProtocol",
    "LLMExecutorProtocol",
    "PostLLMExecutorProtocol",
]


@runtime_checkable
class LLMExecutorProtocol(Protocol):
    """Invokes the language model with prepared messages."""

    async def execute(
        self, messages: List[BaseMessage], context: Any, tracker: Any
    ) -> "LLMResult":
        """Invoke the selected model and return the LLM result."""
        ...


@runtime_checkable
class PostLLMExecutorProtocol(Protocol):
    """Runs async post-turn persistence and hooks."""

    async def execute(
        self,
        request: Any,
        llm_result: "LLMResult",
        pre_llm_result: "PreLLMResult",
        tracker: Any,
    ) -> None:
        """Dispatch post-response persistence and hooks."""
        ...


@runtime_checkable
class KBRefinementExecutorProtocol(Protocol):
    """Runs optional Pass 2 KB refinement when selected KB context requires it."""

    def should_refine(
        self, kb_context: Any, response_text: str, response_mode: str = "auto"
    ) -> bool:
        """Check if KB refinement should run."""
        ...

    async def execute(
        self,
        original_response: str,
        kb_context: Any,
        tracker: Any,
        response_mode: str = "auto",
        evidence_messages: Optional[List[Any]] = None,
        prior_token_usage: Optional[dict] = None,
    ) -> "LLMResult":
        """Execute KB refinement and return refined result or original on failure."""
        ...
