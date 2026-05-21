"""Memory compression contracts.

Used by: PersistenceCoordinator
Implemented by: DefaultCompressionStrategy
Wired in: PostTurnContainer
"""

from typing import Any, Dict, List, Protocol, runtime_checkable

from langchain_core.messages import BaseMessage

__all__ = ["MemoryCompressionProtocol"]


@runtime_checkable
class MemoryCompressionProtocol(Protocol):
	"""Compresses conversation history to fit token budgets."""

	def compress_and_rollup(
		self,
		*,
		messages: List[BaseMessage],
		prior_summary: str,
		keep_recent: int,
		max_token_limit: int,
		turn_count: int = 0,
	) -> Dict[str, Any]:
		"""
		Compress older messages and generate updated summary.

		Returns:
			Dict with keys: summary, retained_messages, compression_applied, rollup_applied
		"""
		...

	def should_compress(self, messages: List[BaseMessage], turn_count: int) -> tuple[bool, str]:
		"""Return whether compression should run and the trigger reason."""
		...

	def generate_rolling_summary(
		self,
		user_text: str,
		ai_text: str,
		prior_summary: str,
		full_history: List[BaseMessage] | None = None,
		turn_count: int = 0,
	) -> str:
		"""Generate the rolling summary while preserving exact fact anchors."""
		...
