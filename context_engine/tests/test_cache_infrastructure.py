"""
Tests for caching infrastructure setup.
"""
import pytest
from datetime import datetime
from shared_layer.cache import BaseCache, CacheEntry, CacheStatistics
from context_engine.models.cache_models import (
    CachedResponse,
    SemanticCacheEntry,
    ToolCacheEntry,
    RequestTiming,
    CacheStatisticsSnapshot
)
from context_engine.config.cache_config import (
    SemanticCacheConfig,
    ToolCacheConfig,
    MemoryCompressionConfig,
    CachingConfig
)


class TestCacheModels:
    """Test cache data models."""
    
    def test_cached_response_creation(self):
        """Test CachedResponse model can be created."""
        response = CachedResponse(
            response="Test response",
            timestamp=datetime.utcnow(),
            similarity_score=0.95,
            session_id="test-session",
            query_text="Test query"
        )
        assert response.response == "Test response"
        assert response.similarity_score == 0.95
        assert response.session_id == "test-session"
    
    def test_semantic_cache_entry_creation(self):
        """Test SemanticCacheEntry model can be created."""
        entry = SemanticCacheEntry(
            query_embedding=[0.1, 0.2, 0.3],
            query_text="Test query",
            response="Test response",
            session_id="test-session",
            timestamp=datetime.utcnow()
        )
        assert len(entry.query_embedding) == 3
        assert entry.access_count == 0
    
    def test_tool_cache_entry_creation(self):
        """Test ToolCacheEntry model can be created."""
        entry = ToolCacheEntry(
            tool_name="test_tool",
            tool_args={"arg1": "value1"},
            result={"output": "test"},
            timestamp=datetime.utcnow(),
            ttl=300
        )
        assert entry.tool_name == "test_tool"
        assert entry.hit_count == 0
    
    def test_request_timing_creation(self):
        """Test RequestTiming model can be created."""
        timing = RequestTiming(
            total_time=1.5,
            cache_check_time=0.1,
            llm_time=1.0
        )
        assert timing.total_time == 1.5
        assert timing.cache_check_time == 0.1
    
    def test_cache_statistics_snapshot(self):
        """Test CacheStatisticsSnapshot with hit rate calculation."""
        stats = CacheStatisticsSnapshot(
            semantic_cache_hits=80,
            semantic_cache_misses=20,
            tool_cache_hits=60,
            tool_cache_misses=40
        )
        assert stats.semantic_hit_rate == 0.8
        assert stats.tool_hit_rate == 0.6


class TestCacheConfiguration:
    """Test cache configuration models."""
    
    def test_semantic_cache_config_defaults(self):
        """Test SemanticCacheConfig default values."""
        config = SemanticCacheConfig()
        assert config.enabled is True
        assert config.similarity_threshold == 0.92
        assert config.ttl_seconds == 3600
        assert config.max_entries == 10000
    
    def test_semantic_cache_config_validation(self):
        """Test SemanticCacheConfig validation."""
        # Valid threshold
        config = SemanticCacheConfig(similarity_threshold=0.95)
        assert config.similarity_threshold == 0.95
        
        # Invalid threshold should raise error
        with pytest.raises(ValueError):
            SemanticCacheConfig(similarity_threshold=1.5)
    
    def test_tool_cache_config_defaults(self):
        """Test ToolCacheConfig default values."""
        config = ToolCacheConfig()
        assert config.enabled is True
        assert config.default_ttl == 300
        assert config.tool_specific_ttl == {}
    
    def test_tool_cache_config_with_specific_ttls(self):
        """Test ToolCacheConfig with tool-specific TTLs."""
        config = ToolCacheConfig(
            tool_specific_ttl={
                "database_query": 600,
                "api_call": 180
            }
        )
        assert config.tool_specific_ttl["database_query"] == 600
        assert config.tool_specific_ttl["api_call"] == 180
    
    def test_memory_compression_config_defaults(self):
        """Test MemoryCompressionConfig default values."""
        config = MemoryCompressionConfig()
        assert config.enabled is True
        assert config.token_threshold == 0.8
        assert config.compression_target == 0.6
        assert config.keep_recent_messages == 3
    
    def test_caching_config_composition(self):
        """Test CachingConfig composes all sub-configs."""
        config = CachingConfig()
        assert isinstance(config.semantic_cache, SemanticCacheConfig)
        assert isinstance(config.tool_cache, ToolCacheConfig)
        assert isinstance(config.memory_compression, MemoryCompressionConfig)


class TestBaseCache:
    """Test base cache interface."""
    
    def test_base_cache_is_abstract(self):
        """Test BaseCache cannot be instantiated directly."""
        with pytest.raises(TypeError):
            BaseCache()
    
    def test_cache_entry_creation(self):
        """Test CacheEntry model can be created."""
        entry = CacheEntry(
            value="test_value",
            timestamp=datetime.utcnow(),
            ttl=300,
            metadata={"key": "value"}
        )
        assert entry.value == "test_value"
        assert entry.ttl == 300
        assert entry.metadata["key"] == "value"
    
    def test_cache_statistics_hit_rate(self):
        """Test CacheStatistics hit rate calculation."""
        stats = CacheStatistics(hits=80, misses=20)
        stats.update_hit_rate()
        assert stats.hit_rate == 0.8
        
        # Test zero division
        stats_empty = CacheStatistics()
        stats_empty.update_hit_rate()
        assert stats_empty.hit_rate == 0.0


class TestConfigurationLoading:
    """Test configuration can be loaded from YAML."""
    
    def test_yaml_config_exists(self):
        """Test that context_engine_config.yaml exists and has caching section."""
        import yaml
        from pathlib import Path
        
        config_path = Path("context_engine/config/context_engine_config.yaml")
        assert config_path.exists(), "Configuration file should exist"
        
        with open(config_path, 'r') as f:
            config_data = yaml.safe_load(f)
        
        assert 'caching' in config_data, "Configuration should have caching section"
        assert 'semantic_cache' in config_data['caching']
        assert 'tool_cache' in config_data['caching']
        assert 'memory_compression' in config_data['caching']
        assert 'performance' in config_data, "Configuration should have performance section"
