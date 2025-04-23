"""
ChunkReranker reorders context chunks by relevance or quality score.
Helps surface the most important chunks to the top before building the prompt.
"""

from context_engine.models.context_chunk import ContextChunk
from typing import List

class ChunkReranker:
    def rerank(self, chunks: List[ContextChunk]) -> List[ContextChunk]:
        """
        Reorders context chunks using score, heuristics, or ML model.

        Args:
            chunks: A list of context chunks to sort

        Returns:
            A sorted list of context chunks
        """
        # TODO: Sort chunks by score, recency, or semantic similarity
        raise NotImplementedError