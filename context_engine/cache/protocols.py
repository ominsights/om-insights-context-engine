"""Cache-layer contracts.

Used by: CacheInterceptor, response cache tiers, cache similarity helpers
Implemented by: TieredResponseCache, SimilarityEvaluator
Wired in: CachingContainer
"""

from typing import Any, Dict, List, Optional, Protocol, Tuple, runtime_checkable

__all__ = [
	"ResponseCacheProtocol",
	"SimilarityEvaluatorProtocol",
]


@runtime_checkable
class ResponseCacheProtocol(Protocol):
	"""Response-cache contract used by the cache interceptor facade."""

	async def get(self, request: Any, scope: Any) -> Optional[Dict[str, Any]]:
		"""Return a cached response payload, or None on miss/failure."""
		...

	async def set(
		self,
		request: Any,
		scope: Any,
		response: str,
		response_mode: Optional[str] = None,
		metadata: Optional[Dict[str, Any]] = None,
		ttl: Optional[int] = None,
		tool_results: Optional[Any] = None,
		context_strategy: Optional[Dict[str, Any]] = None,
		grounding_guard_result: Optional[Dict[str, Any]] = None,
	) -> None:
		"""Persist a response-cache payload best-effort."""
		...

	async def invalidate_session(self, session_id: str) -> Dict[str, int]:
		"""Invalidate cache entries for one session."""
		...

	async def invalidate_business(self, business_id: str) -> Dict[str, int]:
		"""Invalidate cache entries for one business."""
		...

	async def get_stats(self) -> Dict[str, Any]:
		"""Return response-cache stats."""
		...


@runtime_checkable
class SimilarityEvaluatorProtocol(Protocol):
	"""Reusable semantic similarity evaluation for any cache layer."""

	def embed(self, text: str) -> List[float]:
		"""Compute normalized embedding for a text."""
		...

	def similarity(self, embedding_a: List[float], embedding_b: List[float]) -> float:
		"""Cosine similarity between two normalized embeddings."""
		...

	def is_match(
		self,
		query_embedding: List[float],
		candidate_embedding: List[float],
		threshold: Optional[float] = None,
	) -> Tuple[bool, float]:
		"""Evaluate if two embeddings match above threshold. Returns (match, score)."""
		...

	def find_best_match(
		self,
		query_embedding: List[float],
		candidates: List[List[float]],
		threshold: Optional[float] = None,
	) -> Optional[Any]:
		"""Find the best matching candidate above threshold."""
		...

	def find_all_matches(
		self,
		query_embedding: List[float],
		candidates: List[List[float]],
		threshold: Optional[float] = None,
	) -> List[Any]:
		"""Find all matching candidates above threshold, sorted by score descending."""
		...
