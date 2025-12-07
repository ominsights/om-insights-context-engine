"""
Unit tests for semantic cache (without Redis dependency).
"""
import pytest
import numpy as np
from context_engine.cache.semantic_cache import SemanticCache
from unittest.mock import Mock, AsyncMock, patch


class TestSemanticCacheLogic:
    """Test semantic cache logic without Redis."""
    
    def test_embedding_generation(self):
        """Test that embeddings are generated correctly."""
        # Create a mock Redis client
        mock_redis = AsyncMock()
        
        cache = SemanticCache(
            redis_client=mock_redis,
            similarity_threshold=0.92
        )
        
        # Generate embeddings for two similar texts
        text1 = "What is the weather today"
        text2 = "What is the weather today"
        
        embedding1 = cache._generate_embedding(text1)
        embedding2 = cache._generate_embedding(text2)
        
        # Check embeddings are lists of floats
        assert isinstance(embedding1, list)
        assert isinstance(embedding2, list)
        assert all(isinstance(x, float) for x in embedding1)
        
        # Identical texts should have identical embeddings
        assert embedding1 == embedding2
    
    def test_similarity_computation(self):
        """Test cosine similarity computation."""
        mock_redis = AsyncMock()
        
        cache = SemanticCache(
            redis_client=mock_redis,
            similarity_threshold=0.92
        )
        
        # Test identical vectors
        vec1 = [1.0, 0.0, 0.0]
        vec2 = [1.0, 0.0, 0.0]
        similarity = cache._compute_similarity(vec1, vec2)
        assert similarity == pytest.approx(1.0, abs=0.01)
        
        # Test orthogonal vectors
        vec3 = [1.0, 0.0, 0.0]
        vec4 = [0.0, 1.0, 0.0]
        similarity = cache._compute_similarity(vec3, vec4)
        assert similarity == pytest.approx(0.0, abs=0.01)
        
        # Test opposite vectors (clamped to 0.0 for semantic cache)
        vec5 = [1.0, 0.0, 0.0]
        vec6 = [-1.0, 0.0, 0.0]
        similarity = cache._compute_similarity(vec5, vec6)
        # Similarity is clamped to [0, 1] range, so opposite vectors return 0.0
        assert similarity == pytest.approx(0.0, abs=0.01)
    
    def test_embedding_hash_consistency(self):
        """Test that embedding hashing is consistent."""
        mock_redis = AsyncMock()
        
        cache = SemanticCache(
            redis_client=mock_redis,
            similarity_threshold=0.92
        )
        
        embedding = [0.1, 0.2, 0.3, 0.4]
        hash1 = cache._hash_embedding(embedding)
        hash2 = cache._hash_embedding(embedding)
        
        # Same embedding should produce same hash
        assert hash1 == hash2
        assert isinstance(hash1, str)
        assert len(hash1) == 16  # We truncate to 16 chars
    
    def test_cache_key_generation(self):
        """Test cache key generation."""
        mock_redis = AsyncMock()
        
        cache = SemanticCache(
            redis_client=mock_redis,
            similarity_threshold=0.92
        )
        
        session_id = "test-session-123"
        embedding_hash = "abc123def456"
        
        key = cache._compute_cache_key(session_id, embedding_hash)
        
        assert key == f"semantic_cache:{session_id}:{embedding_hash}"
        assert session_id in key
        assert embedding_hash in key
    
    def test_semantic_similarity_threshold(self):
        """Test that similar queries have high similarity."""
        mock_redis = AsyncMock()
        
        cache = SemanticCache(
            redis_client=mock_redis,
            similarity_threshold=0.92
        )
        
        # Generate embeddings for similar texts
        text1 = "What is the weather like today"
        text2 = "What is the weather like today"  # Identical
        text3 = "How is the weather today"  # Similar
        text4 = "The quick brown fox jumps"  # Different
        
        emb1 = cache._generate_embedding(text1)
        emb2 = cache._generate_embedding(text2)
        emb3 = cache._generate_embedding(text3)
        emb4 = cache._generate_embedding(text4)
        
        # Identical texts should have perfect similarity
        sim_identical = cache._compute_similarity(emb1, emb2)
        assert sim_identical >= 0.99
        
        # Similar texts should have high similarity
        sim_similar = cache._compute_similarity(emb1, emb3)
        assert sim_similar > 0.7  # Should be reasonably similar
        
        # Different texts should have lower similarity
        sim_different = cache._compute_similarity(emb1, emb4)
        assert sim_different < sim_similar
    
    def test_configuration_parameters(self):
        """Test that configuration parameters are set correctly."""
        mock_redis = AsyncMock()
        
        cache = SemanticCache(
            redis_client=mock_redis,
            similarity_threshold=0.95,
            ttl_seconds=7200,
            max_entries=5000
        )
        
        assert cache.similarity_threshold == 0.95
        assert cache.ttl_seconds == 7200
        assert cache.max_entries == 5000
        assert cache.cache_prefix == "semantic_cache"
    
    def test_statistics_initialization(self):
        """Test that statistics are initialized correctly."""
        mock_redis = AsyncMock()
        
        cache = SemanticCache(
            redis_client=mock_redis,
            similarity_threshold=0.92
        )
        
        assert cache.stats.semantic_cache_hits == 0
        assert cache.stats.semantic_cache_misses == 0
        assert cache.stats.eviction_count == 0
        assert cache.stats.avg_similarity_score == 0.0


class TestSemanticCacheEdgeCases:
    """Test edge cases in semantic cache."""
    
    def test_zero_vector_similarity(self):
        """Test similarity with zero vectors."""
        mock_redis = AsyncMock()
        
        cache = SemanticCache(
            redis_client=mock_redis,
            similarity_threshold=0.92
        )
        
        vec_zero = [0.0, 0.0, 0.0]
        vec_normal = [1.0, 2.0, 3.0]
        
        # Zero vector should return 0 similarity
        similarity = cache._compute_similarity(vec_zero, vec_normal)
        assert similarity == 0.0
    
    def test_empty_embedding_hash(self):
        """Test hashing of empty embedding."""
        mock_redis = AsyncMock()
        
        cache = SemanticCache(
            redis_client=mock_redis,
            similarity_threshold=0.92
        )
        
        empty_embedding = []
        hash_result = cache._hash_embedding(empty_embedding)
        
        # Should still produce a valid hash
        assert isinstance(hash_result, str)
        assert len(hash_result) == 16
