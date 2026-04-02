# context_engine/cache/embedding_service.py
"""
Local Embedding Service — zero external API calls.

Uses sentence-transformers to generate embeddings locally.
~5ms per query on CPU, ~1ms on GPU.

Model: all-MiniLM-L6-v2 (384 dimensions)
- 75% less memory than OpenAI's 1536-dim text-embedding-3-small
- Quality is sufficient for cache similarity matching (not RAG retrieval)
- Zero cost, zero rate limits, zero network latency
- Already in requirements.txt via sentence-transformers>=2.2.0
"""

from typing import List

import numpy as np

from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("embedding-service")


class LocalEmbeddingService:
    """
    Local embedding generation using sentence-transformers.

    Lazy-loads the model on first call to avoid blocking startup
    when cache is disabled.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize embedding service.

        Args:
            model_name: sentence-transformers model name.
                        Default: all-MiniLM-L6-v2 (384 dims, fast, good quality).
        """
        self._model_name = model_name
        self._model = None
        self._dimension: int = 0

    def _ensure_model(self) -> None:
        """Lazy-load model on first use."""
        if self._model is not None:
            return

        from sentence_transformers import SentenceTransformer

        logger.info(f"Loading embedding model: {self._model_name}")
        self._model = SentenceTransformer(self._model_name)
        self._dimension = self._model.get_sentence_embedding_dimension()
        logger.info(
            f"Embedding model loaded: {self._model_name} ({self._dimension} dimensions)"
        )

    @property
    def dimension(self) -> int:
        """Embedding dimension count. Triggers model load if needed."""
        self._ensure_model()
        return self._dimension

    def preload(self) -> None:
        """
        Explicitly load the model.

        Call during app startup to avoid first-request latency.
        """
        self._ensure_model()

    def generate(self, text: str) -> List[float]:
        """
        Generate normalized embedding vector.

        Args:
            text: Input text

        Returns:
            List of floats (length = self.dimension)
        """
        self._ensure_model()
        return self._model.encode(text, normalize_embeddings=True).tolist()

    def generate_bytes(self, text: str) -> bytes:
        """
        Generate embedding as raw FLOAT32 bytes for Redis vector storage.

        Args:
            text: Input text

        Returns:
            Raw bytes (length = dimension * 4)
        """
        self._ensure_model()
        embedding = self._model.encode(text, normalize_embeddings=True)
        return np.array(embedding, dtype=np.float32).tobytes()
