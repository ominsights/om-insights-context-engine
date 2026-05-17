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
	) -> Dict[str, Any]:
		"""
		Compress older messages and generate updated summary.

		Returns:
			Dict with keys: summary, retained_messages, compression_applied, rollup_applied
		"""
		...
