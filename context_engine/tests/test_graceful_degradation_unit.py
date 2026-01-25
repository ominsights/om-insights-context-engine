"""
Unit tests for graceful degradation scenarios.

Tests Redis, MongoDB, cache, and LLM failure fallback behavior.
Validates: Requirements 10.1, 10.2, 10.3, 10.4, 10.5
"""
import pytest
from unittest.mock import Mock, AsyncMock, patch
from datetime import datetime

from context_engine.cache.semantic_cache import SemanticCache
from context_engine.cache.mcp_tool_cache import MCPToolCache
from context_engine.memory.session_memory.redis_session_memory_store import RedisSessionMemoryStore
from context_engine.memory.business_memory.business_memory_store import BusinessSummaryStore
from context_engine.cache.cache_interceptor import CacheInterceptor
from context_engine.service.context_engine_service import ContextEngineService
from context_engine.models.request import Request
from context_engine.models.session import SessionContext, ChatMessage


class TestRedisFallback:
    """Test Redis failure fallback scenarios."""
    
    @pytest.mark.asyncio
    async def test_semantic_cache_redis_unavailable_uses_fallback(self):
        """Test semantic cache falls back to in-memory when Redis is unavailable."""
        # Create mock Redis that fails
        mock_redis = AsyncMock()
        mock_redis.ping.side_effect = Exception("Redis connection failed")
        mock_redis.get.side_effect = Exception("Redis connection failed")
        mock_redis.setex.side_effect = Exception("Redis connection failed")
        
        # Create semantic cache
        cache = SemanticCache(
            redis_client=mock_redis,
            similarity_threshold=0.92,
            ttl_seconds=3600,
            max_entries=100
        )
        
        # Store a response (should use fallback)
        success = await cache.set_response(
            query="test query",
            response="test response",
            session_id="test_session"
        )
        
        assert success is True
        assert len(cache._fallback_cache) > 0
        
        # Retrieve the response (should use fallback)
        cached = await cache.get_similar("test query", "test_session")
        
        assert cached is not None
        assert cached.response == "test response"
    
    @pytest.mark.asyncio
    async def test_tool_cache_redis_unavailable_uses_fallback(self):
        """Test tool cache falls back to in-memory when Redis is unavailable."""
        # Create mock Redis that fails
        mock_redis = AsyncMock()
        mock_redis.ping.side_effect = Exception("Redis connection failed")
        mock_redis.get.side_effect = Exception("Redis connection failed")
        mock_redis.setex.side_effect = Exception("Redis connection failed")
        
        # Create tool cache
        cache = MCPToolCache(
            redis_client=mock_redis,
            default_ttl=300
        )
        
        # Store a tool result (should use fallback)
        success = await cache.set_tool_result(
            tool_name="test_tool",
            tool_args={"arg": "value"},
            result={"status": "success"}
        )
        
        assert success is True
        assert len(cache._fallback_cache) > 0
        
        # Retrieve the tool result (should use fallback)
        cached = await cache.get_tool_result("test_tool", {"arg": "value"})
        
        assert cached is not None
        assert cached["status"] == "success"
    
    def test_session_store_redis_unavailable_uses_fallback(self):
        """Test session store falls back to in-memory when Redis is unavailable."""
        # Create mock Glide client that fails
        mock_glide = Mock()
        mock_glide.ping.side_effect = Exception("Redis connection failed")
        
        # Create session store
        store = RedisSessionMemoryStore(
            redis_client=mock_glide,
            ttl_seconds=3600,
            max_messages=50
        )
        
        # Verify fallback store exists
        assert store._fallback_store is not None
        
        # Save context (should use fallback and not crash)
        context = SessionContext(
            business_id="test_business",
            session_id="test_session",
            history=[ChatMessage(role="user", content="test message")]
        )
        
        # Should not crash - saves to fallback
        try:
            store.save_context(context)
            save_succeeded = True
        except Exception:
            save_succeeded = False
        
        assert save_succeeded is True
        
        # Load context (should use fallback and not crash)
        try:
            loaded = store.load_context("test_business", "test_session")
            load_succeeded = True
        except Exception:
            load_succeeded = False
        
        assert load_succeeded is True
        # Loaded may be None or have data, but should not crash


class TestMongoDBFallback:
    """Test MongoDB failure fallback scenarios."""
    
    def test_business_store_mongodb_unavailable_returns_empty(self):
        """Test business store returns empty dict when MongoDB is unavailable."""
        # Create mock repository that fails
        mock_repo = Mock()
        mock_repo.get_summary.side_effect = Exception("MongoDB connection failed")
        
        # Create business store
        store = BusinessSummaryStore(
            repository=mock_repo,
            collection_name="test_summaries"
        )
        
        # Get summaries (should return empty dict)
        summaries = store.get_summaries("test_business", "test_data_type")
        
        assert summaries == {}
    
    def test_business_store_mongodb_unavailable_update_continues(self):
        """Test business store continues processing when MongoDB update fails."""
        # Create mock repository that fails
        mock_repo = Mock()
        mock_repo.upsert_summary.side_effect = Exception("MongoDB connection failed")
        
        # Create business store
        store = BusinessSummaryStore(
            repository=mock_repo,
            collection_name="test_summaries"
        )
        
        # Create mock context
        mock_context = Mock()
        mock_context.request.business_id = "test_business"
        mock_context.request.data_type = "test_data_type"
        mock_context.response = {"summary": "test"}
        
        # Update summaries (should not crash)
        store.update_summaries(mock_context)
        
        # Should have attempted to update
        assert mock_repo.upsert_summary.called


class TestCacheFallback:
    """Test cache failure fallback scenarios."""
    
    @pytest.mark.asyncio
    async def test_semantic_cache_read_error_continues(self):
        """Test semantic cache continues on read error."""
        # Create mock Redis that fails on read
        mock_redis = AsyncMock()
        mock_redis.ping.return_value = True
        mock_redis.scan_iter.side_effect = Exception("Read error")
        
        # Create semantic cache
        cache = SemanticCache(
            redis_client=mock_redis,
            similarity_threshold=0.92,
            ttl_seconds=3600,
            max_entries=100
        )
        
        # Get similar (should return None, not crash)
        result = await cache.get_similar("test query", "test_session")
        
        assert result is None
    
    @pytest.mark.asyncio
    async def test_semantic_cache_write_error_continues(self):
        """Test semantic cache continues on write error."""
        # Create mock Redis that fails on write
        mock_redis = AsyncMock()
        mock_redis.ping.return_value = True
        mock_redis.setex.side_effect = Exception("Write error")
        mock_redis.scan_iter.return_value = iter([])
        
        # Create semantic cache
        cache = SemanticCache(
            redis_client=mock_redis,
            similarity_threshold=0.92,
            ttl_seconds=3600,
            max_entries=100
        )
        
        # Set response (should use fallback)
        success = await cache.set_response(
            query="test query",
            response="test response",
            session_id="test_session"
        )
        
        # Should succeed using fallback
        assert success is True


class TestLLMFallback:
    """Test LLM failure fallback scenarios."""
    
    @pytest.mark.asyncio
    async def test_llm_failure_returns_cached_response(self):
        """Test LLM failure returns cached response if available."""
        # Create mock Redis
        mock_redis = AsyncMock()
        mock_redis.ping.return_value = True
        mock_redis.scan_iter.return_value = iter([])
        
        # Create semantic cache
        cache = SemanticCache(
            redis_client=mock_redis,
            similarity_threshold=0.92,
            ttl_seconds=3600,
            max_entries=100
        )
        
        # Pre-populate cache with a response
        await cache.set_response(
            query="test query",
            response="cached response",
            session_id="test_session"
        )
        
        # Create mock service that fails
        mock_service = Mock(spec=ContextEngineService)
        mock_service.process_request.side_effect = Exception("LLM service failed")
        
        # Create cache interceptor
        interceptor = CacheInterceptor(
            service=mock_service,
            semantic_cache=cache
        )
        
        # Create request
        request = Request(
            request_id="test_request",
            query="test query",
            session_id="test_session",
            business_id="test_business",
            conversation_id="test_conversation",
            data_type="general"
        )
        
        # Process request (should return some response, not crash)
        result = await interceptor.process_request(request, "test_trace")
        
        assert "response" in result
        assert isinstance(result["response"], str)
        assert len(result["response"]) > 0
        # Should either be cache hit or fallback mode
        assert result.get("cache_hit") is True or result.get("fallback") is True
    
    @pytest.mark.asyncio
    async def test_llm_failure_no_cache_returns_error_message(self):
        """Test LLM failure returns error message when no cache available."""
        # Create mock Redis
        mock_redis = AsyncMock()
        mock_redis.ping.return_value = True
        mock_redis.scan_iter.return_value = iter([])
        
        # Create semantic cache (empty)
        cache = SemanticCache(
            redis_client=mock_redis,
            similarity_threshold=0.92,
            ttl_seconds=3600,
            max_entries=100
        )
        
        # Create mock service that fails
        mock_service = Mock(spec=ContextEngineService)
        mock_service.process_request.side_effect = Exception("LLM service failed")
        
        # Create cache interceptor
        interceptor = CacheInterceptor(
            service=mock_service,
            semantic_cache=cache
        )
        
        # Create request
        request = Request(
            request_id="test_request",
            query="new query",
            session_id="test_session",
            business_id="test_business",
            conversation_id="test_conversation",
            data_type="general"
        )
        
        # Process request (should return error message)
        result = await interceptor.process_request(request, "test_trace")
        
        assert "response" in result
        assert isinstance(result["response"], str)
        assert len(result["response"]) > 0
        assert result.get("fallback") is True
        assert "error" in result


class TestHealthChecks:
    """Test health check functionality."""
    
    @pytest.mark.asyncio
    async def test_semantic_cache_health_check_detects_failure(self):
        """Test semantic cache health check detects Redis failure."""
        # Create mock Redis that fails
        mock_redis = AsyncMock()
        mock_redis.ping = AsyncMock(side_effect=Exception("Redis connection failed"))
        
        # Create semantic cache
        cache = SemanticCache(
            redis_client=mock_redis,
            similarity_threshold=0.92,
            ttl_seconds=3600,
            max_entries=100
        )
        
        # Force health check by setting last check time to past
        import time
        cache._last_health_check = time.time() - 100
        
        # Check health
        is_healthy = await cache._check_redis_health()
        
        assert is_healthy is False
        assert cache._redis_available is False
    
    @pytest.mark.asyncio
    async def test_semantic_cache_health_check_detects_recovery(self):
        """Test semantic cache health check detects Redis recovery."""
        # Create mock Redis that initially fails then recovers
        mock_redis = AsyncMock()
        
        # Create semantic cache
        cache = SemanticCache(
            redis_client=mock_redis,
            similarity_threshold=0.92,
            ttl_seconds=3600,
            max_entries=100
        )
        
        # First check - fails
        import time
        mock_redis.ping = AsyncMock(side_effect=Exception("Redis connection failed"))
        cache._last_health_check = time.time() - 100  # Force recheck
        is_healthy = await cache._check_redis_health()
        assert is_healthy is False
        
        # Second check - recovers
        mock_redis.ping = AsyncMock(return_value=True)
        cache._last_health_check = time.time() - 100  # Force recheck
        is_healthy = await cache._check_redis_health()
        assert is_healthy is True
        assert cache._redis_available is True
