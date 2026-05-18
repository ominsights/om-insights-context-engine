"""Top-level Context Engine phase contracts.

Used by: ContextEnginePipelineOrchestrator
Implemented by: DefaultPreLLMPhase, DefaultLLMPhase, DefaultPostLLMPhase,
KBRefinementPhase
Wired in: ContextEngineContainer
"""

from typing import Any, List, Optional, Protocol, TYPE_CHECKING, runtime_checkable

from langchain_core.messages import BaseMessage

if TYPE_CHECKING:
	from context_engine.models.phase_results import LLMResult, PreLLMResult

__all__ = [
	"KBRefinementPhaseProtocol",
	"LLMPhaseProtocol",
	"PostLLMPhaseProtocol",
	"PreLLMPhaseProtocol",
]


@runtime_checkable
class PreLLMPhaseProtocol(Protocol):
	"""Loads context, executes tools, and builds final prompt messages."""

	async def execute(self, request: Any, tracker: Any) -> "PreLLMResult":
		"""Execute pre-LLM phase."""
		...


@runtime_checkable
class LLMPhaseProtocol(Protocol):
	"""Invokes the language model with prepared messages."""

	async def execute(self, messages: List[BaseMessage], context: Any, tracker: Any) -> "LLMResult":
		"""Execute LLM phase."""
		...


@runtime_checkable
class PostLLMPhaseProtocol(Protocol):
	"""Runs async post-turn persistence and hooks."""

	async def execute(
		self,
		request: Any,
		llm_result: "LLMResult",
		pre_llm_result: "PreLLMResult",
		tracker: Any,
	) -> None:
		"""Execute post-LLM phase."""
		...


@runtime_checkable
class KBRefinementPhaseProtocol(Protocol):
	"""Runs optional Pass 2 KB refinement when selected KB context requires it."""

	def should_refine(self, kb_context: Any, response_text: str, response_mode: str = "auto") -> bool:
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
