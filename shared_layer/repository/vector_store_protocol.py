# shared_layer/repository/vector_store_protocol.py
"""
Vector Store Protocol — Standard interface for vector storage backends.

This protocol defines the contract for any vector store implementation,
enabling consistent vector operations across all OmInsights services.

Implementations:
- S3VectorsStore: AWS S3 Vectors (cost-optimized, serverless)
- MongoDBVectorStore: MongoDB Atlas Vector Search (existing infrastructure)

Usage:
    from shared_layer.repository import VectorStoreProtocol
    
    class MyVectorStore(VectorStoreProtocol):
        def store_vectors(self, vectors, index_name): ...
        def query_vectors(self, query_vector, index_name, top_k, filters): ...
        def delete_vectors(self, document_id, index_name): ...
"""
from typing import Protocol, List, Dict, Any, Optional, runtime_checkable


@runtime_checkable
class VectorStoreProtocol(Protocol):
    """
    Protocol for vector storage backends.
    
    All vector stores must implement these three operations:
    - store_vectors: Write vectors with metadata
    - query_vectors: Similarity search with optional filters
    - delete_vectors: Remove vectors by document ID
    
    Index naming convention:
        {business_id}/documents - Per-business document vectors
        {business_id}/tools - Per-business tool vectors (future)
    
    Vector format:
        {
            "id": "chunk_{document_id}_{chunk_index:04d}",
            "vector": [0.1, 0.2, ...],  # 1024-dim for Titan v2
            "metadata": {
                "document_id": "...",
                "business_id": "...",
                "chunk_index": 0,
                "content": "...",
                ...
            }
        }
    """

    def store_vectors(
        self,
        vectors: List[Dict[str, Any]],
        index_name: str,
    ) -> None:
        """
        Store vectors with metadata.
        
        Args:
            vectors: List of dicts with 'id', 'vector', 'metadata' keys.
            index_name: Logical index name (e.g., '{business_id}/documents').
            
        Raises:
            VectorStoreError: If storage fails.
        """
        ...

    def delete_vectors(
        self,
        document_id: str,
        index_name: str,
    ) -> int:
        """
        Delete all vectors for a document.
        
        Args:
            document_id: Document ID to delete vectors for.
            index_name: Logical index name.
            
        Returns:
            Number of vectors deleted.
            
        Raises:
            VectorStoreError: If deletion fails.
        """
        ...

    def query_vectors(
        self,
        query_vector: List[float],
        index_name: str,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Query similar vectors.
        
        Args:
            query_vector: Query embedding vector.
            index_name: Logical index name.
            top_k: Number of results to return.
            filters: Optional metadata filters (e.g., {"business_id": "xxx"}).
            
        Returns:
            List of dicts with 'id', 'score', 'metadata' keys.
            Sorted by similarity score (highest first).
            
        Raises:
            VectorStoreError: If query fails.
        """
        ...
