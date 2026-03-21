# shared_layer/repository/__init__.py
"""
Repository interfaces and base classes.

Available:
- BedRockRepository: Base class for Bedrock embedding operations
- VectorStoreProtocol: Protocol for vector storage backends
"""

from shared_layer.repository.bedrock_repository import BedRockRepository
from shared_layer.repository.vector_store_protocol import VectorStoreProtocol

__all__ = ["BedRockRepository", "VectorStoreProtocol"]
