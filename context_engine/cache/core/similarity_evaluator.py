# context_engine/cache/core/similarity_evaluator.py
"""
Similarity Evaluator — Reusable semantic similarity primitive for cache layers.

This is a standalone evaluation component. It does NOT know about Redis, tool
results, sessions, or any specific cache layer. It answers one question:
"How similar are these two texts, and does that similarity exceed a threshold?"

Used by:
  - Layer 1 (MCPToolCache): Are cached tool results relevant to this new query?
  - Tier 2 (future session cache): Is a previous turn's context reusable?
  - Any future cache layer that needs semantic matching.

Design (from steering — context-engine.md §2):
  - Protocol defined in context_engine.cache.protocols (SimilarityEvaluatorProtocol)
  - Concrete implementation here
  - DI container is the ONLY place that imports this class
  - All consumers depend on the protocol, not this class

Embedding model: Injected via LocalEmbeddingService (all-MiniLM-L6-v2, 384 dims).
  - 5ms per embedding on CPU, zero external API calls
  - Normalized embeddings → cosine similarity = dot product (fast)
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

from context_engine.cache.core.embedding_service import LocalEmbeddingService
from context_engine.cache.protocols import SimilarityEvaluatorProtocol
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("similarity-evaluator")


@dataclass(frozen=True)
class SimilarityMatch:
	"""Result of a similarity evaluation."""
	matched: bool
	score: float
	index: int  # Index of the best match in candidates (-1 if no match)


class SimilarityEvaluator(SimilarityEvaluatorProtocol):
	"""
	Reusable semantic similarity evaluator.

	Stateless, thread-safe, horizontally scalable.
	No mutable state — safe to use as a DI singleton across all requests.
	"""

	def __init__(self, embedding_service: LocalEmbeddingService, default_threshold: float = 0.85):
		"""
		Initialize the evaluator.

		Args:
			embedding_service: Local embedding model for vector generation.
			default_threshold: Default cosine similarity threshold for match decisions.
			                   0.85 is safe for same-scope comparisons (same document/session).
			                   Callers can override per-call via threshold parameter.
		"""
		self._embedder = embedding_service
		self._default_threshold = default_threshold

	@property
	def default_threshold(self) -> float:
		return self._default_threshold

	def embed(self, text: str) -> List[float]:
		"""
		Compute normalized embedding for a text (synchronous, CPU-bound ~5ms).

		For async contexts, callers should use asyncio.to_thread(evaluator.embed, text)
		to avoid blocking the event loop.

		Returns a list of floats (384 dimensions for all-MiniLM-L6-v2).
		Normalized → cosine similarity = dot product.
		"""
		try:
			return self._embedder.generate(text)
		except Exception as e:
			logger.warning(f"Embedding generation failed: {e}")
			return []

	def similarity(self, embedding_a: List[float], embedding_b: List[float]) -> float:
		"""
		Cosine similarity between two normalized embeddings.

		Since embeddings are L2-normalized by sentence-transformers,
		cosine similarity = dot product. No division needed.

		Returns:
			Float between -1.0 and 1.0 (typically 0.0 to 1.0 for text).
		"""
		if not embedding_a or not embedding_b:
			return 0.0
		if len(embedding_a) != len(embedding_b):
			return 0.0

		try:
			import numpy as np
		except ImportError:
			logger.warning("Similarity comparison skipped: install the local-embeddings extra to enable semantic cache")
			return 0.0

		a = np.array(embedding_a, dtype=np.float32)
		b = np.array(embedding_b, dtype=np.float32)
		return float(np.dot(a, b))

	def is_match(self, query_embedding: List[float], candidate_embedding: List[float],
				 threshold: Optional[float] = None) -> Tuple[bool, float]:
		"""
		Evaluate if two embeddings match above threshold.

		Args:
			query_embedding: Embedding of the new query.
			candidate_embedding: Embedding of a cached query.
			threshold: Override threshold (uses default if None).

		Returns:
			Tuple of (is_match: bool, similarity_score: float).
		"""
		t = threshold if threshold is not None else self._default_threshold
		score = self.similarity(query_embedding, candidate_embedding)
		return score >= t, score

	def find_best_match(self, query_embedding: List[float],
						candidates: List[List[float]],
						threshold: Optional[float] = None) -> Optional[SimilarityMatch]:
		"""
		Find the best matching candidate above threshold.

		Compares query_embedding against all candidates and returns the
		highest-scoring match that exceeds the threshold. Returns None
		if no candidate meets the threshold.

		Args:
			query_embedding: Embedding of the new query.
			candidates: List of cached query embeddings to compare against.
			threshold: Override threshold (uses default if None).

		Returns:
			SimilarityMatch with (matched=True, score, index) or None if no match.
		"""
		if not query_embedding or not candidates:
			return None

		t = threshold if threshold is not None else self._default_threshold
		best_score = -1.0
		best_index = -1

		for i, candidate in enumerate(candidates):
			score = self.similarity(query_embedding, candidate)
			if score > best_score:
				best_score = score
				best_index = i

		if best_score >= t:
			return SimilarityMatch(matched=True, score=best_score, index=best_index)

		return None

	def find_all_matches(self, query_embedding: List[float],
						 candidates: List[List[float]],
						 threshold: Optional[float] = None) -> List[SimilarityMatch]:
		"""
		Find all matching candidates above threshold, sorted by score descending.

		Args:
			query_embedding: Embedding of the new query.
			candidates: List of cached query embeddings to compare against.
			threshold: Override threshold (uses default if None).

		Returns:
			List of SimilarityMatch objects.
		"""
		if not query_embedding or not candidates:
			return []

		t = threshold if threshold is not None else self._default_threshold
		matches = []

		for i, candidate in enumerate(candidates):
			score = self.similarity(query_embedding, candidate)
			if score >= t:
				matches.append(SimilarityMatch(matched=True, score=score, index=i))

		# Sort by score descending
		matches.sort(key=lambda m: m.score, reverse=True)
		return matches
