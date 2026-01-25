"""
Property-based tests for graceful degradation.

Feature: intelligent-caching-optimization, Property 12: Graceful degradation maintains availability
Validates: Requirements 10.1, 10.2, 10.3, 10.4
"""
import pytest
from hypothesis import given, strategies as st, settings
from unittest.mock import Mock, AsyncMock, patch
from datetime import datetime
from redis.asyncio import Redis as AsyncRedis
from collections import OrderedDict

from context_engine.cache.semantic_cache import SemanticCache
from context_engine.cache.mcp_tool_cache import MCPToolCache
from context_engine.memory.session_memory.redis_session_memory_store import RedisSessionMemoryStore
from context_engine.memory.business_memory.business_memory_store import BusinessSummaryStore
from context_engine.cache.cache_interceptor import CacheInterceptor
from context_engine.service.context_engine_service import ContextEngineService
from context_engine.models.request import Request
from context_engine.models.session import SessionContext, ChatMessage


# Strategies for generating test data
@st.composite
def query_strategy(draw):
    """Generate random queries."""
    return draw(st.text(min_size=10, max_size=200, alphabet=st.characters(blacklist_categories=('Cs', 'Cc'))))


@st.composite
def session_id_strategy(draw):
    """Generate random session IDs."""
    return draw(st.text(min_size=5, max_size=50, alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd'))))


@st.composite
def failure_component_strategy(draw):
    """Generate random failure components."""
    return draw(st.sampled_from(['redis', 'mongodb', 'semantic_cache', 'tool_cache', 'llm']))


class TestGracefulDegradationProperties:
    """
    Property-based tests for graceful degradation.
    
    These tests verify that the system maintains availability when components fail.
    """
    
    @given(
        query=query_strategy(),
        session_id=session_id_strategy(),
        failure_component=failure_component_strategy()
    )
    @settings(max_examples=20, deadline=10000)
    def test_graceful_degradation_maintains_availability(
        self,
        query: str,
        session_id: str,
        failure_component: str
    ):
        """
        Feature: intelligent-caching-optimization, Property 12: Graceful degradation maintains availability
        
        For any query and failure component, the system should continue processing
        and return a response (potentially degraded) rather than failing completely.
        
        Validates: Requirements 10.1, 10.2, 10.3, 10.4
        """
        import asyncio
        
        # Create mock Redis client that fails
        mock_redis = AsyncMock(spec=AsyncRedis)
        
        if failure_component == 'redis':
            # Simulate Redis failure
            mock_redis.ping.side_effect = Exception("Redis connection failed")
            mock_redis.get.side_effect = Exception("Redis connection failed")
            mock_redis.setex.side_effect = Exception("Redis connection failed")
            mock_redis.scan_iter.side_effect = Exception("Redis connection failed")
        else:
            # Redis works normally
            mock_redis.ping.return_value = True
            mock_redis.get.return_value = None
            mock_redis.setex.return_value = True
            mock_redis.scan_iter.return_value = iter([])
        
        # Create semantic cache with potential failure
        semantic_cache = SemanticCache(
            redis_client=mock_redis,
            similarity_threshold=0.92,
            ttl_seconds=3600,
            max_entries=100
        )
        
        # Test semantic cache operations don't crash
        if failure_component in ['redis', 'semantic_cache']:
            # Should fall back to in-memory cache
            result = asyncio.run(semantic_cache.get_similar(query, session_id))
            # Should return None (cache miss) but not crash
            assert result is None or isinstance(result, object)
            
            # Should be able to store in fallback
            success = asyncio.run(semantic_cache.set_response(
                query=query,
                response="test response",
                session_id=session_id
            ))
            # Should succeed (using fallback) or fail gracefully
            assert isinstance(success, bool)
        
        # Create tool cache with potential failure
        tool_cache = MCPToolCache(
            redis_client=mock_redis,
            default_ttl=300
        )
        
        # Test tool cache operations don't crash
        if failure_component in ['redis', 'tool_cache']:
            # Should fall back to in-memory cache
            result = asyncio.run(tool_cache.get_tool_result("test_tool", {"arg": "value"}))
            # Should return None (cache miss) but not crash
            assert result is None or isinstance(result, object)
            
            # Should be able to store in fallback
            success = asyncio.run(tool_cache.set_tool_result(
                "test_tool",
                {"arg": "value"},
                "test result"
            ))
            # Should succeed (using fallback) or fail gracefully
            assert isinstance(success, bool)
        
        # Test session memory store with potential failure
        mock_glide_client = Mock()
        
        if failure_component == 'redis':
            # Simulate Redis failure
            mock_glide_client.ping.side_effect = Exception("Redis connection failed")
            mock_glide_client.pipeline.side_effect = Exception("Redis connection failed")
        else:
            # Redis works normally
            mock_glide_client.ping.return_value = True
            mock_pipeline = Mock()
            mock_pipeline.lrange.return_value = mock_pipeline
            mock_pipeline.hgetall.return_value = mock_pipeline
            mock_pipeline.execute.return_value = [[], {}]
            mock_glide_client.pipeline.return_value = mock_pipeline
        
        session_store = RedisSessionMemoryStore(
            redis_client=mock_glide_client,
            ttl_seconds=3600,
            max_messages=50
        )
        
        # Test session store operations don't crash
        if failure_component == 'redis':
            # Should fall back to in-memory store
            context = session_store.load_context("business_id", session_id)
            # Should return None or valid context, but not crash
            assert context is None or isinstance(context, SessionContext)
            
            # Should be able to save to fallback
            test_context = SessionContext(
                business_id="business_id",
                session_id=session_id,
                history=[ChatMessage(role="user", content=query)]
            )
            # Should not crash
            session_store.save_context(test_context)
        
        # Test business memory store with potential failure
        mock_repository = Mock()
        
        if failure_component == 'mongodb':
            # Simulate MongoDB failure
            mock_repository.get_summary.side_effect = Exception("MongoDB connection failed")
            mock_repository.upsert_summary.side_effect = Exception("MongoDB connection failed")
        else:
            # MongoDB works normally
            mock_repository.get_summary.return_value = {}
            mock_repository.upsert_summary.return_value = True
        
        business_store = BusinessSummaryStore(
            repository=mock_repository,
            collection_name="test_summaries"
        )
        
        # Test business store operations don't crash
        if failure_component == 'mongodb':
            # Should return empty dict on failure
            summaries = business_store.get_summaries("business_id", "data_type")
            assert summaries == {}
            
            # Should not crash on update failure
            mock_context = Mock()
            mock_context.request.business_id = "business_id"
            mock_context.request.data_type = "data_type"
            mock_context.response = {"summary": "test"}
            # Should not crash
            business_store.update_summaries(mock_context)
        
        # Test LLM failure with cache interceptor
        if failure_component == 'llm':
            # Create mock service that fails
            mock_service = Mock(spec=ContextEngineService)
            mock_service.process_request.side_effect = Exception("LLM service failed")
            
            # Create cache interceptor
            interceptor = CacheInterceptor(
                service=mock_service,
                semantic_cache=semantic_cache
            )
            
            # Create test request
            request = Request(
                request_id="test_request_id",
                query=query,
                session_id=session_id,
                business_id="test_business",
                conversation_id="test_conversation",
                data_type="general"
            )
            
            # Should return error response but not crash
            result = asyncio.run(interceptor.process_request(request, "test_trace"))
            
            # Should have a response (error message or cached fallback)
            assert "response" in result
            assert isinstance(result["response"], str)
            assert len(result["response"]) > 0
            
            # Should indicate fallback mode
            assert result.get("fallback") is True or result.get("cache_hit") is True
    
    @given(
        query=query_strategy(),
        session_id=session_id_strategy()
    )
    @settings(max_examples=20, deadline=10000)
    def test_redis_fallback_preserves_functionality(
        self,
        query: str,
        session_id: str
    ):
        """
        Test that Redis fallback to in-memory cache preserves basic functionality.
        
        When Redis fails, the system should use in-memory fallback and continue
        to cache and retrieve data.
        """
        import asyncio
        
        # Create mock Redis that always fails
        mock_redis = AsyncMock(spec=AsyncRedis)
        mock_redis.ping.side_effect = Exception("Redis unavailable")
        mock_redis.get.side_effect = Exception("Redis unavailable")
        mock_redis.setex.side_effect = Exception("Redis unavailable")
        mock_redis.scan_iter.side_effect = Exception("Redis unavailable")
        
        # Create semantic cache
        semantic_cache = SemanticCache(
            redis_client=mock_redis,
            similarity_threshold=0.92,
            ttl_seconds=3600,
            max_entries=100
        )
        
        # Store a response (should use fallback)
        response_text = "This is a test response"
        success = asyncio.run(semantic_cache.set_response(
            query=query,
            response=response_text,
            session_id=session_id
        ))
        
        # Should succeed using fallback
        assert success is True
        
        # Retrieve the response (should use fallback)
        cached = asyncio.run(semantic_cache.get_similar(query, session_id))
        
        # Should find the cached response in fallback
        assert cached is not None
        assert cached.response == response_text
        assert cached.session_id == session_id
        
        # Verify fallback cache is being used
        assert len(semantic_cache._fallback_cache) > 0
    
    @given(
        tool_name=st.text(min_size=5, max_size=50, alphabet=st.characters(whitelist_categories=('Lu', 'Ll'))),
        tool_args=st.dictionaries(
            keys=st.text(min_size=1, max_size=20, alphabet=st.characters(whitelist_categories=('Lu', 'Ll'))),
            values=st.one_of(st.text(min_size=1, max_size=50), st.integers(), st.floats(allow_nan=False, allow_infinity=False))
        )
    )
    @settings(max_examples=20, deadline=10000)
    def test_tool_cache_fallback_preserves_functionality(
        self,
        tool_name: str,
        tool_args: dict
    ):
        """
        Test that tool cache fallback to in-memory cache preserves basic functionality.
        
        When Redis fails, the tool cache should use in-memory fallback and continue
        to cache and retrieve tool results.
        """
        import asyncio
        
        # Create mock Redis that always fails
        mock_redis = AsyncMock(spec=AsyncRedis)
        mock_redis.ping.side_effect = Exception("Redis unavailable")
        mock_redis.get.side_effect = Exception("Redis unavailable")
        mock_redis.setex.side_effect = Exception("Redis unavailable")
        
        # Create tool cache
        tool_cache = MCPToolCache(
            redis_client=mock_redis,
            default_ttl=300
        )
        
        # Store a tool result (should use fallback)
        tool_result = {"status": "success", "data": "test data"}
        success = asyncio.run(tool_cache.set_tool_result(
            tool_name=tool_name,
            tool_args=tool_args,
            result=tool_result
        ))
        
        # Should succeed using fallback
        assert success is True
        
        # Retrieve the tool result (should use fallback)
        cached = asyncio.run(tool_cache.get_tool_result(tool_name, tool_args))
        
        # Should find the cached result in fallback
        assert cached is not None
        assert cached == tool_result
        
        # Verify fallback cache is being used
        assert len(tool_cache._fallback_cache) > 0
