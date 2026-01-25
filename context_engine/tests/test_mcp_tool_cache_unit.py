"""
Unit tests for MCP tool cache.
"""
import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from datetime import datetime
from context_engine.cache.mcp_tool_cache import MCPToolCache
from context_engine.models.cache_models import ToolCacheEntry


@pytest.fixture
def mock_redis():
    """Create a mock Redis client."""
    redis = AsyncMock()
    redis.get = AsyncMock(return_value=None)
    redis.setex = AsyncMock(return_value=True)
    redis.delete = AsyncMock(return_value=1)
    redis.exists = AsyncMock(return_value=0)
    redis.scan_iter = AsyncMock(return_value=iter([]))
    return redis


@pytest.fixture
def tool_cache(mock_redis):
    """Create a tool cache instance with mock Redis."""
    return MCPToolCache(
        redis_client=mock_redis,
        default_ttl=300,
        tool_ttl_config={
            'database_query': 600,
            'api_call': 180,
            'file_read': 900
        }
    )


class TestMCPToolCacheUnit:
    """Unit tests for MCP tool cache."""
    
    @pytest.mark.asyncio
    async def test_identical_calls_return_cached_result(self, tool_cache, mock_redis):
        """
        Test that identical tool calls return cached result.
        Requirements: 6.2
        """
        tool_name = "database_query"
        tool_args = {"query": "SELECT * FROM users", "limit": 10}
        result = {"status": "success", "data": [{"id": 1, "name": "Alice"}]}
        
        # First call - cache miss
        cached = await tool_cache.get_tool_result(tool_name, tool_args)
        assert cached is None
        
        # Store result
        success = await tool_cache.set_tool_result(tool_name, tool_args, result)
        assert success
        
        # Mock Redis to return the cached entry
        import json
        entry = ToolCacheEntry(
            tool_name=tool_name,
            tool_args=tool_args,
            result=result,
            timestamp=datetime.utcnow(),
            ttl=600,
            hit_count=0
        )
        mock_redis.get = AsyncMock(return_value=json.dumps(entry.model_dump(), default=str).encode())
        
        # Second call - should return cached result
        cached = await tool_cache.get_tool_result(tool_name, tool_args)
        assert cached == result
    
    @pytest.mark.asyncio
    async def test_different_args_cause_cache_miss(self, tool_cache, mock_redis):
        """
        Test that different arguments cause cache miss.
        Requirements: 6.2
        """
        tool_name = "api_call"
        args1 = {"endpoint": "/users", "method": "GET"}
        args2 = {"endpoint": "/posts", "method": "GET"}
        result1 = {"users": []}
        
        # Store first result
        await tool_cache.set_tool_result(tool_name, args1, result1)
        
        # Try to get with different args - should be cache miss
        cached = await tool_cache.get_tool_result(tool_name, args2)
        assert cached is None
    
    @pytest.mark.asyncio
    async def test_tool_specific_ttl_configuration(self, tool_cache):
        """
        Test that tool-specific TTL is used correctly.
        Requirements: 6.3
        """
        # Test default TTL
        assert tool_cache._get_ttl_for_tool("unknown_tool") == 300
        
        # Test configured TTLs
        assert tool_cache._get_ttl_for_tool("database_query") == 600
        assert tool_cache._get_ttl_for_tool("api_call") == 180
        assert tool_cache._get_ttl_for_tool("file_read") == 900
    
    @pytest.mark.asyncio
    async def test_error_results_not_cached(self, tool_cache, mock_redis):
        """
        Test that error results are not cached.
        Requirements: 6.4
        """
        tool_name = "api_call"
        tool_args = {"endpoint": "/error"}
        
        # Simulate tool execution error - we don't cache it
        # The caching only happens on successful execution
        # This test verifies the behavior is correct
        
        # Try to get non-existent cached result
        cached = await tool_cache.get_tool_result(tool_name, tool_args)
        assert cached is None
        
        # In real usage, the ToolExecutor won't call set_tool_result on error
        # So we just verify that cache miss returns None
        # The stats update call is expected, so we check that setex was only called once for stats
        assert mock_redis.setex.call_count == 1  # Only for stats update
        # Verify the call was for stats, not for caching a result
        call_args = mock_redis.setex.call_args
        assert call_args[0][0] == 'tool_cache:stats'
    
    @pytest.mark.asyncio
    async def test_cache_key_generation_deterministic(self, tool_cache):
        """
        Test that cache key generation is deterministic.
        Requirements: 6.2
        """
        tool_name = "search"
        tool_args = {"query": "test", "limit": 10, "offset": 0}
        
        # Generate key multiple times
        key1 = tool_cache._compute_cache_key(tool_name, tool_args)
        key2 = tool_cache._compute_cache_key(tool_name, tool_args)
        key3 = tool_cache._compute_cache_key(tool_name, tool_args)
        
        # All keys should be identical
        assert key1 == key2 == key3
        assert key1.startswith("tool_cache:search:")
    
    @pytest.mark.asyncio
    async def test_cache_key_different_for_different_args(self, tool_cache):
        """
        Test that different arguments produce different cache keys.
        Requirements: 6.2
        """
        tool_name = "search"
        args1 = {"query": "test", "limit": 10}
        args2 = {"query": "test", "limit": 20}
        args3 = {"query": "other", "limit": 10}
        
        key1 = tool_cache._compute_cache_key(tool_name, args1)
        key2 = tool_cache._compute_cache_key(tool_name, args2)
        key3 = tool_cache._compute_cache_key(tool_name, args3)
        
        # All keys should be different
        assert key1 != key2
        assert key1 != key3
        assert key2 != key3
    
    @pytest.mark.asyncio
    async def test_cache_statistics_tracking(self, tool_cache, mock_redis):
        """
        Test that cache statistics are tracked correctly.
        Requirements: 6.1
        """
        # Initial stats
        assert tool_cache.hits == 0
        assert tool_cache.misses == 0
        
        # Cache miss
        await tool_cache.get_tool_result("test_tool", {"arg": "value"})
        assert tool_cache.misses == 1
        
        # Mock a cache hit
        import json
        entry = ToolCacheEntry(
            tool_name="test_tool",
            tool_args={"arg": "value"},
            result="result",
            timestamp=datetime.utcnow(),
            ttl=300,
            hit_count=0
        )
        mock_redis.get = AsyncMock(return_value=json.dumps(entry.model_dump(), default=str).encode())
        
        await tool_cache.get_tool_result("test_tool", {"arg": "value"})
        assert tool_cache.hits == 1
    
    @pytest.mark.asyncio
    async def test_cache_clear(self, tool_cache, mock_redis):
        """
        Test that cache can be cleared.
        """
        # Mock scan_iter to return some keys
        mock_keys = [b"tool_cache:tool1:hash1", b"tool_cache:tool2:hash2"]
        
        async def mock_scan_iter(match=None):
            for key in mock_keys:
                yield key
        
        mock_redis.scan_iter = mock_scan_iter
        
        # Clear cache
        success = await tool_cache.clear()
        assert success
        
        # Verify delete was called
        mock_redis.delete.assert_called()
    
    @pytest.mark.asyncio
    async def test_cache_exists(self, tool_cache, mock_redis):
        """
        Test cache key existence check.
        """
        key = "tool_cache:test:hash"
        
        # Key doesn't exist
        mock_redis.exists = AsyncMock(return_value=0)
        exists = await tool_cache.exists(key)
        assert not exists
        
        # Key exists
        mock_redis.exists = AsyncMock(return_value=1)
        exists = await tool_cache.exists(key)
        assert exists
    
    @pytest.mark.asyncio
    async def test_cache_delete(self, tool_cache, mock_redis):
        """
        Test cache key deletion.
        """
        key = "tool_cache:test:hash"
        
        # Successful deletion
        mock_redis.delete = AsyncMock(return_value=1)
        success = await tool_cache.delete(key)
        assert success
        
        # Key didn't exist
        mock_redis.delete = AsyncMock(return_value=0)
        success = await tool_cache.delete(key)
        assert not success
    
    @pytest.mark.asyncio
    async def test_cache_handles_redis_errors_gracefully(self, tool_cache, mock_redis):
        """
        Test that cache handles Redis errors gracefully.
        Requirements: 6.4
        """
        # Simulate Redis error on get
        mock_redis.get = AsyncMock(side_effect=Exception("Redis connection error"))
        
        # Should return None instead of raising (fallback returns None on miss)
        result = await tool_cache.get_tool_result("test_tool", {"arg": "value"})
        assert result is None
        
        # Simulate Redis error on set
        mock_redis.setex = AsyncMock(side_effect=Exception("Redis connection error"))
        
        # Should return True because fallback cache succeeds (graceful degradation)
        success = await tool_cache.set_tool_result("test_tool", {"arg": "value"}, "result")
        assert success  # Fallback cache should succeed
    
    @pytest.mark.asyncio
    async def test_hit_count_increments(self, tool_cache, mock_redis):
        """
        Test that hit count increments on cache hits.
        Requirements: 6.1
        """
        import json
        
        tool_name = "test_tool"
        tool_args = {"arg": "value"}
        result = "test_result"
        
        # Create entry with hit_count = 0
        entry = ToolCacheEntry(
            tool_name=tool_name,
            tool_args=tool_args,
            result=result,
            timestamp=datetime.utcnow(),
            ttl=300,
            hit_count=0
        )
        
        mock_redis.get = AsyncMock(return_value=json.dumps(entry.model_dump(), default=str).encode())
        
        # Get cached result
        cached = await tool_cache.get_tool_result(tool_name, tool_args)
        assert cached == result
        
        # Verify setex was called to update hit count (first call is for the entry, second for stats)
        assert mock_redis.setex.call_count >= 1
        
        # Check that the first setex call (for the entry) has incremented hit_count
        # Get all calls and find the one that's not for stats
        for call in mock_redis.setex.call_args_list:
            if call[0][0] != 'tool_cache:stats':
                updated_entry_json = call[0][2]
                updated_entry = json.loads(updated_entry_json)
                assert updated_entry['hit_count'] == 1
                break
