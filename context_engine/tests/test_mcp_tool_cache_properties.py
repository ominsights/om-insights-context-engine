"""
Property-based tests for MCP tool cache.
Feature: intelligent-caching-optimization
"""
import pytest
import asyncio
from hypothesis import given, settings, strategies as st
from hypothesis import assume
from datetime import datetime
from redis.asyncio import Redis as AsyncRedis
from context_engine.cache.mcp_tool_cache import MCPToolCache


# Shared cache instance
_shared_cache = None
_shared_redis = None


async def get_shared_tool_cache():
    """Get or create shared tool cache instance."""
    global _shared_cache, _shared_redis
    if _shared_cache is None:
        _shared_redis = AsyncRedis(
            host='localhost',
            port=6379,
            db=14,
            decode_responses=False
        )
        _shared_cache = MCPToolCache(
            redis_client=_shared_redis,
            default_ttl=300,
            tool_ttl_config={
                'database_query': 600,
                'api_call': 180,
                'file_read': 900
            }
        )
    return _shared_cache


# Hypothesis strategies
@st.composite
def tool_name_strategy(draw):
    """Generate valid tool names."""
    names = ['database_query', 'api_call', 'file_read', 'search', 'compute', 'transform']
    return draw(st.sampled_from(names))


@st.composite
def tool_args_strategy(draw):
    """Generate tool arguments dictionary."""
    # Generate a dictionary with various types of values
    num_keys = draw(st.integers(min_value=1, max_value=5))
    args = {}
    
    for i in range(num_keys):
        key = f"arg_{i}"
        value_type = draw(st.sampled_from(['string', 'int', 'float', 'bool']))
        
        if value_type == 'string':
            args[key] = draw(st.text(min_size=1, max_size=50))
        elif value_type == 'int':
            args[key] = draw(st.integers(min_value=-1000, max_value=1000))
        elif value_type == 'float':
            args[key] = draw(st.floats(min_value=-1000.0, max_value=1000.0, allow_nan=False, allow_infinity=False))
        else:
            args[key] = draw(st.booleans())
    
    return args


@st.composite
def tool_result_strategy(draw):
    """Generate tool execution results."""
    result_type = draw(st.sampled_from(['string', 'dict', 'list']))
    
    if result_type == 'string':
        return draw(st.text(min_size=10, max_size=500))
    elif result_type == 'dict':
        return {
            'status': 'success',
            'data': draw(st.text(min_size=10, max_size=200)),
            'count': draw(st.integers(min_value=0, max_value=100))
        }
    else:
        return draw(st.lists(st.text(min_size=5, max_size=50), min_size=1, max_size=10))


class TestMCPToolCacheProperties:
    """Property-based tests for MCP tool cache."""
    
    @pytest.mark.asyncio
    @given(
        tool_name=tool_name_strategy(),
        tool_args=tool_args_strategy(),
        result=tool_result_strategy(),
        call_count=st.integers(min_value=2, max_value=10)
    )
    @settings(max_examples=100, deadline=10000)
    async def test_property_9_tool_cache_prevents_redundant_calls(
        self,
        tool_name,
        tool_args,
        result,
        call_count
    ):
        """
        Feature: intelligent-caching-optimization, Property 9: Tool cache prevents redundant calls
        
        For any MCP tool call with identical name and arguments within the TTL window,
        the tool should not be executed more than once.
        
        This test verifies that:
        1. First call stores result in cache
        2. Subsequent identical calls return cached result
        3. Cache key is deterministic (same args = same key)
        4. Result is consistent across all calls
        
        Validates: Requirements 6.2
        """
        cache = await get_shared_tool_cache()
        
        try:
            # First call - should be a cache miss, so we store the result
            initial_result = await cache.get_tool_result(tool_name, tool_args)
            assert initial_result is None, "First call should be a cache miss"
            
            # Store the result
            success = await cache.set_tool_result(tool_name, tool_args, result)
            assert success, "Should successfully cache tool result"
            
            # Make multiple subsequent calls with identical arguments
            for i in range(call_count):
                cached_result = await cache.get_tool_result(tool_name, tool_args)
                
                # Property: All subsequent calls should return the cached result
                assert cached_result is not None, f"Call {i+1} should return cached result"
                assert cached_result == result, f"Call {i+1} should return identical result"
            
            # Verify cache statistics
            stats = await cache.get_stats()
            assert stats['tool_cache_hits'] >= call_count, "Should have recorded cache hits"
            
        finally:
            # Cleanup
            cache_key = cache._compute_cache_key(tool_name, tool_args)
            await cache.delete(cache_key)
    
    @pytest.mark.asyncio
    @given(
        tool_name=tool_name_strategy(),
        tool_args1=tool_args_strategy(),
        tool_args2=tool_args_strategy(),
        result1=tool_result_strategy(),
        result2=tool_result_strategy()
    )
    @settings(max_examples=100, deadline=10000)
    async def test_property_9_different_args_cause_cache_miss(
        self,
        tool_name,
        tool_args1,
        tool_args2,
        result1,
        result2
    ):
        """
        Test that different arguments cause cache miss.
        
        Feature: intelligent-caching-optimization, Property 9: Tool cache prevents redundant calls
        Validates: Requirements 6.2
        """
        # Ensure args are different
        assume(tool_args1 != tool_args2)
        
        cache = await get_shared_tool_cache()
        
        try:
            # Store first result
            await cache.set_tool_result(tool_name, tool_args1, result1)
            
            # Try to get with different args
            cached = await cache.get_tool_result(tool_name, tool_args2)
            
            # Property: Different args should result in cache miss
            assert cached is None, "Different arguments should cause cache miss"
            
            # Store second result
            await cache.set_tool_result(tool_name, tool_args2, result2)
            
            # Verify both are cached independently
            cached1 = await cache.get_tool_result(tool_name, tool_args1)
            cached2 = await cache.get_tool_result(tool_name, tool_args2)
            
            assert cached1 == result1, "First result should be cached"
            assert cached2 == result2, "Second result should be cached"
            assert cached1 != cached2 or result1 == result2, "Results should be independent"
            
        finally:
            # Cleanup
            key1 = cache._compute_cache_key(tool_name, tool_args1)
            key2 = cache._compute_cache_key(tool_name, tool_args2)
            await cache.delete(key1)
            await cache.delete(key2)
    
    @pytest.mark.asyncio
    @given(
        tool_name=tool_name_strategy(),
        tool_args=tool_args_strategy(),
        result=tool_result_strategy()
    )
    @settings(max_examples=100, deadline=10000)
    async def test_property_9_cache_key_deterministic(
        self,
        tool_name,
        tool_args,
        result
    ):
        """
        Test that cache key generation is deterministic.
        
        Feature: intelligent-caching-optimization, Property 9: Tool cache prevents redundant calls
        Validates: Requirements 6.2
        """
        cache = await get_shared_tool_cache()
        
        try:
            # Generate cache key multiple times
            key1 = cache._compute_cache_key(tool_name, tool_args)
            key2 = cache._compute_cache_key(tool_name, tool_args)
            key3 = cache._compute_cache_key(tool_name, tool_args)
            
            # Property: Same inputs should always generate same key
            assert key1 == key2 == key3, "Cache key generation should be deterministic"
            
            # Store and retrieve to verify key works
            await cache.set_tool_result(tool_name, tool_args, result)
            cached = await cache.get_tool_result(tool_name, tool_args)
            
            assert cached == result, "Should retrieve result using deterministic key"
            
        finally:
            # Cleanup
            cache_key = cache._compute_cache_key(tool_name, tool_args)
            await cache.delete(cache_key)
    
    @pytest.mark.asyncio
    @given(
        tool_name=tool_name_strategy(),
        tool_args=tool_args_strategy(),
        result=tool_result_strategy(),
        access_count=st.integers(min_value=1, max_value=20)
    )
    @settings(max_examples=100, deadline=10000)
    async def test_property_9_hit_count_tracking(
        self,
        tool_name,
        tool_args,
        result,
        access_count
    ):
        """
        Test that cache tracks hit counts correctly.
        
        Feature: intelligent-caching-optimization, Property 9: Tool cache prevents redundant calls
        Validates: Requirements 6.2
        """
        cache = await get_shared_tool_cache()
        
        try:
            # Store result
            await cache.set_tool_result(tool_name, tool_args, result)
            
            # Access multiple times
            for _ in range(access_count):
                cached = await cache.get_tool_result(tool_name, tool_args)
                assert cached == result, "Should return cached result"
            
            # Verify hit count in stats
            stats = await cache.get_stats()
            
            # Property: Hit count should reflect number of accesses
            assert stats['tool_cache_hits'] >= access_count, "Should track cache hits"
            
        finally:
            # Cleanup
            cache_key = cache._compute_cache_key(tool_name, tool_args)
            await cache.delete(cache_key)
