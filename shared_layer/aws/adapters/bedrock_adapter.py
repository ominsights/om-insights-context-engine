# shared_layer/aws/adapters/bedrock_adapter.py
"""
Bedrock Embedding Adapter for AWS Bedrock integration.

Generates embeddings using Amazon Titan v2 (1024-dim vectors).
Uses StructuredLogger for consistent JSON logging with trace_id correlation.
"""
import json
from typing import List, Any, Optional

from botocore.exceptions import BotoCoreError, ClientError

from shared_layer.logging.structured_logger import StructuredLogger
from shared_layer.repository.bedrock_repository import BedRockRepository

logger = StructuredLogger.get_logger("bedrock-adapter")


class BedrockEmbeddingAdapter(BedRockRepository):
    """
    Adapter for generating embeddings using Amazon Titan via AWS Bedrock.
    
    Configuration (from YAML config):
        bedrock:
          model_id: amazon.titan-embed-text-v2:0
          dimensions: 1024
    
    Usage:
        adapter = BedrockEmbeddingAdapter(bedrock_client, config)
        embeddings = adapter.embed_batch(["text1", "text2"])
    """
    
    def __init__(
        self,
        bedrock_client,
        config: Optional[Any] = None,
        batch_size: int = 10,
    ):
        super().__init__(bedrock_client, config)
        self.client = bedrock_client
        
        # Read model_id from config (supports both dict and DI Configuration)
        self.model_id = self._get_config_value("bedrock.model_id", "amazon.titan-embed-text-v2:0")
        self.batch_size = batch_size
        
        logger.info(
            "BedrockEmbeddingAdapter initialized",
            component="BedrockEmbeddingAdapter",
            model_id=self.model_id,
        )
    
    def embed_batch(self, input_texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a batch of texts.
        
        Titan does not support batch input, so we process serially.
        
        Args:
            input_texts: List of text chunks to embed.
            
        Returns:
            List of embedding vectors (1024-dim for Titan v2).
            
        Raises:
            RuntimeError: If Bedrock API fails.
        """
        embeddings = []
        
        for idx, text in enumerate(input_texts):
            payload = {"inputText": text}
            
            try:
                response = self.client.invoke_model(
                    modelId=self.model_id,
                    body=json.dumps(payload).encode("utf-8"),
                    accept="application/json",
                    contentType="application/json",
                )
                
                body = json.loads(response["body"].read())
                embedding = body.get("embedding")
                
                if not embedding:
                    raise ValueError("Titan response missing 'embedding' key.")
                
                embeddings.append(embedding)
            
            except (BotoCoreError, ClientError) as e:
                logger.error(
                    "Bedrock API error during embedding generation",
                    component="BedrockEmbeddingAdapter",
                    operation="embed_batch",
                    model_id=self.model_id,
                    batch_index=idx,
                    error=str(e),
                )
                raise RuntimeError(f"Bedrock embedding failed: {e}") from e
            except ValueError as e:
                logger.error(
                    "Invalid response from Bedrock",
                    component="BedrockEmbeddingAdapter",
                    operation="embed_batch",
                    model_id=self.model_id,
                    batch_index=idx,
                    error=str(e),
                )
                raise
        
        return embeddings
    
    def _get_config_value(self, key_path: str, default: Any = None) -> Any:
        """Get a config value using dot notation.
        
        Handles both dict configs and dependency-injector Configuration objects.
        """
        if self.config is None:
            return default
        
        keys = key_path.split(".")
        value = self.config
        
        try:
            for key in keys:
                if hasattr(value, key):
                    value = getattr(value, key)
                elif isinstance(value, dict) and key in value:
                    value = value[key]
                else:
                    return default
            
            # Call if it's a provider/callable
            if callable(value):
                return value()
            return value
        except Exception:
            return default
