# shared_layer/aws/adapters/s3_vectors_store.py
"""
S3 Vectors Store — AWS S3 Vectors implementation.

S3 Vectors is AWS's purpose-built vector storage service that provides:
- Sub-second query latency for infrequent queries
- ~100ms latency for frequent queries
- Automatic optimization as data scales
- Metadata filtering for multi-tenant isolation
- Serverless pricing (pay per query + storage)

This is a shared component used by:
- File Processing: Store document embeddings after processing
- MCP Server: Query vectors for document_search tool
- Context Engine: RAG retrieval (future)

Configuration (from YAML config):
    s3_vectors:
      enabled: true/false
      bucket: ominsights-vectors
      region: us-east-1
      index_prefix: indexes

API Reference (boto3 s3vectors client):
    - put_vectors(): Store vectors with metadata
    - query_vectors(): Similarity search with optional filters
    - delete_vectors(): Remove vectors by key
    - list_vectors(): List vectors in an index
"""
from typing import List, Dict, Any, Optional

import boto3
from botocore.exceptions import ClientError

from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("s3-vectors-store")


class S3VectorsStore:
    """
    S3 Vectors implementation using the dedicated s3vectors boto3 client.
    
    Implements VectorStoreProtocol for use across OmInsights services.
    When disabled, logs operations without actual writes (safe for testing).
    When enabled, uses real S3 Vectors API.
    
    Usage:
        from shared_layer.aws.adapters import S3VectorsStore
        
        store = S3VectorsStore(config=worker_config)
        store.store_vectors(vectors, "business_123/documents")
        results = store.query_vectors(query_vec, "business_123/documents", top_k=5)
    """
    
    # Batch size limits per AWS documentation
    MAX_BATCH_SIZE = 100  # Max vectors per put_vectors call
    MAX_DELETE_BATCH = 100  # Max keys per delete_vectors call
    
    def __init__(self, config: Optional[Any] = None):
        """
        Initialize S3 Vectors store.
        
        Args:
            config: Configuration object (dependency-injector Configuration or dict)
        """
        self._config = config
        self.enabled = self._get_config_value("s3_vectors.enabled", False)
        self.bucket = self._get_config_value("s3_vectors.bucket", "ominsights-vectors")
        self.region = self._get_config_value("s3_vectors.region", "us-east-1")
        self.index_prefix = self._get_config_value("s3_vectors.index_prefix", "indexes")
        
        # Initialize boto3 s3vectors client (lazy)
        self._client: Optional[Any] = None
        
        if self.enabled:
            logger.info(
                "S3 Vectors store ENABLED",
                component="S3VectorsStore",
                bucket=self.bucket,
                region=self.region,
            )
        else:
            logger.info(
                "S3 Vectors store DISABLED (stub mode)",
                component="S3VectorsStore",
            )
    
    @property
    def client(self):
        """Lazy initialization of s3vectors client."""
        if self._client is None:
            self._client = boto3.client("s3vectors", region_name=self.region)
        return self._client
    
    def _build_index_name(self, logical_name: str) -> str:
        """
        Build full index name from logical name.
        
        Args:
            logical_name: e.g., "{business_id}/documents"
            
        Returns:
            Full index name, e.g., "indexes.{business_id}.documents"
            (S3 Vectors index names use dots, not slashes)
        """
        # Replace slashes with dots for S3 Vectors naming convention
        safe_name = logical_name.replace("/", ".")
        if self.index_prefix:
            return f"{self.index_prefix}.{safe_name}"
        return safe_name
    
    # ═══════════════════════════════════════════════════════════════════════════
    # STORE VECTORS
    # ═══════════════════════════════════════════════════════════════════════════
    
    def store_vectors(
        self,
        vectors: List[Dict[str, Any]],
        index_name: str,
    ) -> None:
        """
        Store vectors in S3 Vectors bucket.
        
        Args:
            vectors: List of dicts with 'id', 'vector', 'metadata' keys
            index_name: Logical index name (e.g., '{business_id}/documents')
            
        Raises:
            Exception: If storage fails when enabled
        """
        if not self.enabled:
            logger.debug(
                "S3 Vectors stub: would store vectors",
                component="S3VectorsStore",
                index_name=index_name,
                count=len(vectors),
            )
            return
        
        if not vectors:
            logger.debug("No vectors to store", component="S3VectorsStore")
            return
        
        full_index = self._build_index_name(index_name)
        
        try:
            # Process in batches (max 100 per API call)
            for i in range(0, len(vectors), self.MAX_BATCH_SIZE):
                batch = vectors[i:i + self.MAX_BATCH_SIZE]
                
                # Convert to S3 Vectors format
                s3v_vectors = []
                for v in batch:
                    s3v_vector = {
                        "key": v["id"],
                        "data": {"float32": v["vector"]},
                    }
                    # Add metadata if present
                    if v.get("metadata"):
                        s3v_vector["metadata"] = self._sanitize_metadata(v["metadata"])
                    s3v_vectors.append(s3v_vector)
                
                # Call S3 Vectors API
                self.client.put_vectors(
                    vectorBucketName=self.bucket,
                    indexName=full_index,
                    vectors=s3v_vectors,
                )
                
                logger.debug(
                    "S3 Vectors batch stored",
                    component="S3VectorsStore",
                    batch_num=i // self.MAX_BATCH_SIZE + 1,
                    batch_size=len(batch),
                )
            
            logger.info(
                "S3 Vectors: stored vectors",
                component="S3VectorsStore",
                index_name=full_index,
                count=len(vectors),
            )
        
        except ClientError as e:
            error_code = e.response.get("Error", {}).get("Code", "Unknown")
            error_msg = e.response.get("Error", {}).get("Message", str(e))
            logger.error(
                "Failed to store vectors in S3 Vectors",
                component="S3VectorsStore",
                index_name=full_index,
                error_code=error_code,
                error=error_msg,
            )
            raise
        except Exception as e:
            logger.error(
                "Failed to store vectors in S3 Vectors",
                component="S3VectorsStore",
                index_name=full_index,
                error=str(e),
            )
            raise
    
    # ═══════════════════════════════════════════════════════════════════════════
    # DELETE VECTORS
    # ═══════════════════════════════════════════════════════════════════════════
    
    def delete_vectors(
        self,
        document_id: str,
        index_name: str,
    ) -> int:
        """
        Delete vectors for a document from S3 Vectors.
        
        S3 Vectors requires vector keys for deletion. We use the naming convention:
        chunk_{document_id}_{chunk_index:04d}
        
        Since we don't know how many chunks exist, we:
        1. List vectors with document_id filter
        2. Delete all matching keys
        
        Args:
            document_id: Document ID to delete vectors for
            index_name: Logical index name
            
        Returns:
            Number of vectors deleted
        """
        if not self.enabled:
            logger.debug(
                "S3 Vectors stub: would delete vectors",
                component="S3VectorsStore",
                document_id=document_id,
            )
            return 0
        
        full_index = self._build_index_name(index_name)
        deleted_count = 0
        
        try:
            # List vectors with document_id metadata filter
            keys_to_delete = []
            
            paginator_token = None
            while True:
                list_params = {
                    "vectorBucketName": self.bucket,
                    "indexName": full_index,
                    "filter": {"document_id": document_id},
                    "maxResults": 100,
                }
                if paginator_token:
                    list_params["nextToken"] = paginator_token
                
                response = self.client.list_vectors(**list_params)
                
                for vector in response.get("vectors", []):
                    keys_to_delete.append(vector["key"])
                
                paginator_token = response.get("nextToken")
                if not paginator_token:
                    break
            
            # Delete in batches
            if keys_to_delete:
                for i in range(0, len(keys_to_delete), self.MAX_DELETE_BATCH):
                    batch = keys_to_delete[i:i + self.MAX_DELETE_BATCH]
                    
                    self.client.delete_vectors(
                        vectorBucketName=self.bucket,
                        indexName=full_index,
                        keys=batch,
                    )
                    deleted_count += len(batch)
            
            logger.info(
                "S3 Vectors: deleted vectors",
                component="S3VectorsStore",
                document_id=document_id,
                deleted_count=deleted_count,
            )
            return deleted_count
        
        except ClientError as e:
            error_code = e.response.get("Error", {}).get("Code", "Unknown")
            
            # ResourceNotFoundException is OK - means nothing to delete
            if error_code == "ResourceNotFoundException":
                logger.debug(
                    "S3 Vectors: no vectors found to delete",
                    component="S3VectorsStore",
                    document_id=document_id,
                )
                return 0
            
            logger.error(
                "Failed to delete vectors from S3 Vectors",
                component="S3VectorsStore",
                document_id=document_id,
                error_code=error_code,
            )
            raise
        except Exception as e:
            logger.error(
                "Failed to delete vectors from S3 Vectors",
                component="S3VectorsStore",
                document_id=document_id,
                error=str(e),
            )
            raise
    
    # ═══════════════════════════════════════════════════════════════════════════
    # QUERY VECTORS
    # ═══════════════════════════════════════════════════════════════════════════
    
    def query_vectors(
        self,
        query_vector: List[float],
        index_name: str,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Query similar vectors from S3 Vectors.
        
        Args:
            query_vector: Query embedding vector
            index_name: Logical index name
            top_k: Number of results to return
            filters: Optional metadata filters (e.g., {"business_id": "xxx"})
            
        Returns:
            List of dicts with 'id', 'score', 'metadata' keys
        """
        if not self.enabled:
            logger.debug(
                "S3 Vectors stub: would query vectors",
                component="S3VectorsStore",
                index_name=index_name,
                top_k=top_k,
            )
            return []
        
        full_index = self._build_index_name(index_name)
        
        try:
            query_params = {
                "vectorBucketName": self.bucket,
                "indexName": full_index,
                "queryVector": {"float32": query_vector},
                "topK": top_k,
                "returnMetadata": True,
                "returnDistance": True,
            }
            
            # Add filter if provided
            if filters:
                query_params["filter"] = filters
            
            response = self.client.query_vectors(**query_params)
            
            # Convert response to standard format
            results = []
            for v in response.get("vectors", []):
                results.append({
                    "id": v["key"],
                    "score": 1.0 - v.get("distance", 0),  # Convert distance to similarity
                    "metadata": v.get("metadata", {}),
                })
            
            logger.debug(
                "S3 Vectors: query complete",
                component="S3VectorsStore",
                index_name=full_index,
                results_count=len(results),
            )
            
            return results
        
        except ClientError as e:
            error_code = e.response.get("Error", {}).get("Code", "Unknown")
            logger.error(
                "Failed to query vectors from S3 Vectors",
                component="S3VectorsStore",
                index_name=full_index,
                error_code=error_code,
            )
            raise
        except Exception as e:
            logger.error(
                "Failed to query vectors from S3 Vectors",
                component="S3VectorsStore",
                index_name=full_index,
                error=str(e),
            )
            raise
    
    # ═══════════════════════════════════════════════════════════════════════════
    # HELPERS
    # ═══════════════════════════════════════════════════════════════════════════
    
    def _sanitize_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """
        Sanitize metadata for S3 Vectors.
        
        S3 Vectors supports: string, number, boolean, list types.
        Remove None values and convert unsupported types.
        """
        sanitized = {}
        for key, value in metadata.items():
            if value is None:
                continue
            if isinstance(value, (str, int, float, bool)):
                sanitized[key] = value
            elif isinstance(value, list):
                # Filter None from lists
                sanitized[key] = [v for v in value if v is not None]
            else:
                # Convert other types to string
                sanitized[key] = str(value)
        return sanitized
    
    def _get_config_value(self, key_path: str, default: Any = None) -> Any:
        """
        Get a config value using dot notation.
        
        Handles both dict configs and dependency-injector Configuration objects.
        """
        if self._config is None:
            return default
        
        keys = key_path.split(".")
        value = self._config
        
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
    
    # ═══════════════════════════════════════════════════════════════════════════
    # INDEX MANAGEMENT (for infrastructure setup)
    # ═══════════════════════════════════════════════════════════════════════════
    
    def ensure_index_exists(
        self,
        index_name: str,
        dimensions: int = 1024,
        distance_metric: str = "cosine",
    ) -> bool:
        """
        Ensure a vector index exists, creating it if necessary.
        
        This is typically called during infrastructure setup, not during
        normal document processing.
        
        Args:
            index_name: Logical index name
            dimensions: Vector dimensions (1024 for Titan v2)
            distance_metric: "cosine" or "euclidean"
            
        Returns:
            True if index exists or was created
        """
        if not self.enabled:
            return False
        
        full_index = self._build_index_name(index_name)
        
        try:
            # Check if index exists
            self.client.get_vector_index(
                vectorBucketName=self.bucket,
                indexName=full_index,
            )
            logger.debug(
                "S3 Vectors index exists",
                component="S3VectorsStore",
                index_name=full_index,
            )
            return True
        
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") == "ResourceNotFoundException":
                # Create the index
                try:
                    self.client.create_vector_index(
                        vectorBucketName=self.bucket,
                        indexName=full_index,
                        dimension=dimensions,
                        distanceMetric=distance_metric,
                    )
                    logger.info(
                        "S3 Vectors index created",
                        component="S3VectorsStore",
                        index_name=full_index,
                        dimensions=dimensions,
                    )
                    return True
                except ClientError as create_error:
                    logger.error(
                        "Failed to create S3 Vectors index",
                        component="S3VectorsStore",
                        index_name=full_index,
                        error=str(create_error),
                    )
                    return False
            raise
