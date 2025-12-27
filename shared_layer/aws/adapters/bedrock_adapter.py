"""Bedrock embedding adapter for AWS Bedrock integration.

This module provides the BedrockEmbeddingAdapter for generating embeddings
using Amazon Titan. Uses StructuredLogger for consistent JSON logging with
automatic trace_id correlation.
"""

import json
from typing import List
from hashlib import sha256

from botocore.exceptions import BotoCoreError, ClientError

from shared_layer.repository.bedrock_repository import BedRockRepository
from shared_layer.logging.structured_logger import StructuredLogger

logger = StructuredLogger.get_logger()

class BedrockEmbeddingAdapter(BedRockRepository):
    """
    Adapter for generating embeddings using Amazon Titan via AWS Bedrock.
    
    Uses StructuredLogger for consistent JSON logging with trace_id correlation.
    Logs API errors with detailed context for debugging.
    """
    
    def __init__(self, bedrock_client, config, batch_size: int = 10):
        super().__init__(bedrock_client, config)
        self.client = bedrock_client  # Titan client
        self.model_id = "amazon.titan-embed-text-v1"
        self.batch_size = batch_size

    @staticmethod
    def _hash_text(text: str) -> str:
        return sha256(text.encode("utf-8")).hexdigest()

    def embed_batch(self, input_texts: List[str]) -> List[List[float]]:
        """
        Sends one text per Titan request (serially). Titan does not support batch input.

        Args:
            input_texts (List[str]): List of text chunks.

        Returns:
            List[List[float]]: Titan embedding per chunk.
        """
        embeddings = []

        for idx, text in enumerate(input_texts):
            payload = {
                "inputText": text
            }

            try:
                response = self.client.invoke_model(
                    modelId=self.model_id,
                    body=json.dumps(payload).encode("utf-8"),
                    accept="application/json",
                    contentType="application/json"
                )

                body = json.loads(response["body"].read())
                embedding = body.get("embedding")

                if not embedding:
                    raise ValueError("Titan response missing 'embedding' key.")

                embeddings.append(embedding)
                
            except (BotoCoreError, ClientError) as e:
                logger.error(
                    f"Bedrock API error during embedding generation",
                    exc_info=e,
                    component="BedrockEmbeddingAdapter",
                    operation="embed_batch",
                    model_id=self.model_id,
                    batch_index=idx,
                    error_type=type(e).__name__
                )
                raise
            except ValueError as e:
                logger.error(
                    f"Invalid response from Bedrock: {e}",
                    exc_info=e,
                    component="BedrockEmbeddingAdapter",
                    operation="embed_batch",
                    model_id=self.model_id,
                    batch_index=idx,
                    error_type="InvalidResponse"
                )
                raise

        return embeddings

    def enrich_with_embeddings(self, spacy_batches: List[dict]) -> List[dict]:
        """
        Appends Titan embeddings to each 512-token SpaCy-processed chunk.

        Args:
            spacy_batches (List[dict]): Sentence-chunked processed text.

        Returns:
            List[dict]: Enriched with `embedding` field per chunk.
        """
        logger.info(
            "Starting batch embedding enrichment using Amazon Titan",
            component="BedrockEmbeddingAdapter",
            operation="enrich_with_embeddings",
            batch_count=len(spacy_batches)
        )

        texts_to_embed = []
        batch_refs = []

        for idx, batch in enumerate(spacy_batches):
            text = " ".join(batch.get("sentences", []))
            text_hash = self._hash_text(text)
            batch["text_hash"] = text_hash
            texts_to_embed.append(text)
            batch_refs.append((idx, text_hash))

        for i in range(0, len(texts_to_embed), self.batch_size):
            batch_texts = texts_to_embed[i:i + self.batch_size]
            ref_slice = batch_refs[i:i + self.batch_size]

            try:
                embeddings = self.embed_batch(batch_texts)
            except Exception as e:
                logger.error(
                    f"Failed to generate embeddings for batch starting at index {i}",
                    exc_info=e,
                    component="BedrockEmbeddingAdapter",
                    operation="enrich_with_embeddings",
                    batch_start_index=i,
                    batch_size=len(batch_texts),
                    error_type=type(e).__name__
                )
                raise

            if len(embeddings) != len(batch_texts):
                error_msg = f"Titan returned {len(embeddings)} embeddings for {len(batch_texts)} inputs"
                logger.error(
                    error_msg,
                    component="BedrockEmbeddingAdapter",
                    operation="enrich_with_embeddings",
                    expected_count=len(batch_texts),
                    actual_count=len(embeddings)
                )
                raise RuntimeError(error_msg)

            for (batch_idx, expected_hash), embedding in zip(ref_slice, embeddings):
                original_text = " ".join(spacy_batches[batch_idx]["sentences"])
                actual_hash = self._hash_text(original_text)

                if expected_hash != actual_hash:
                    error_msg = f"Hash mismatch on chunk {batch_idx}. Embedding mismatch risk!"
                    logger.error(
                        error_msg,
                        component="BedrockEmbeddingAdapter",
                        operation="enrich_with_embeddings",
                        batch_index=batch_idx
                    )
                    raise ValueError(error_msg)

                if not isinstance(embedding, list) or not all(isinstance(x, (float, int)) for x in embedding):
                    error_msg = f"Invalid embedding format in batch {batch_idx}"
                    logger.error(
                        error_msg,
                        component="BedrockEmbeddingAdapter",
                        operation="enrich_with_embeddings",
                        batch_index=batch_idx
                    )
                    raise ValueError(error_msg)

                spacy_batches[batch_idx]["embedding"] = embedding

        logger.info(
            "All embeddings added successfully",
            component="BedrockEmbeddingAdapter",
            operation="enrich_with_embeddings",
            total_embeddings=len(spacy_batches)
        )
        return spacy_batches