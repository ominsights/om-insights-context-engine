# shared_layer/repository/bedrock_repository.py
"""
Bedrock Repository Interface.

Defines the contract for embedding generation using AWS Bedrock.
"""
from abc import ABC, abstractmethod
from typing import List


class BedRockRepository(ABC):
    """Abstract base class for Bedrock embedding operations."""
    
    def __init__(self, bedrock_client, config):
        self.bedrock_client = bedrock_client
        self.config = config
    
    @abstractmethod
    def embed_batch(self, input_texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a batch of texts.
        
        Args:
            input_texts: List of text strings to embed.
            
        Returns:
            List of embedding vectors.
        """
        pass
