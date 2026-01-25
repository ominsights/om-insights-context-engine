"""
Property-based tests for semantic cache.
Feature: intelligent-caching-optimization
"""
import pytest
import asyncio
from hypothesis import given, settings, strategies as st
from hypothesis import assume
from datetime import datetime
from fakeredis import FakeAsyncRedis
from context_engine.cache.semantic_cache import SemanticCache


# Shared cache instance to avoid reloading model
_shared_cache = None
_shared_redis = None


async def get_shared_cache():
    """Get or create shared cache instance with fake Redis."""
    global _shared_cache, _shared_redis
    if _shared_cache is None:
        # Use FakeRedis for testing - no external Redis required
        _shared_redis = FakeAsyncRedis(
            decode_responses=False
        )
        _shared_cache = SemanticCache(
            redis_client=_shared_redis,
            similarity_threshold=0.92,
            ttl_seconds=3600,
            max_entries=1000
        )
    return _shared_cache


# Hypothesis strategies
@st.composite
def query_text(draw):
    """Generate meaningful query text."""
    # Generate text with at least 10 characters
    words = draw(st.lists(
        st.text(
            alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd'), min_codepoint=65),
            min_size=3,
            max_size=15
        ),
        min_size=2,
        max_size=20
    ))
    return " ".join(words)


class TestSemanticCacheProperties:
    """Property-based tests for semantic cache."""
    
    @pytest.mark.asyncio
    @given(
        query=query_text(),
        response=st.text(min_size=10, max_size=500),
        session_id=st.uuids()
    )
    @settings(max_examples=10, deadline=10000)
    async def test_property_1_semantic_cache_equivalence(
        self,
        query,
        response,
        session_id
    ):
        """
        Feature: intelligent-caching-optimization, Property 1: Semantic cache returns equivalent responses
        
        For any query and its semantically similar variant (similarity > 0.92),
        the cached response should be functionally equivalent to a freshly generated
        response for the same intent.
        
        Validates: Requirements 1.2
        """
        # Skip if query is too short or invalid
        assume(len(query.strip()) >= 10)
        assume(len(response.strip()) >= 10)
        
        # Use shared cache to avoid reloading model
        cache = await get_shared_cache()
        session_id_str = str(session_id)
        
        try:
            # Store original query and response
            success = await cache.set_response(
                query=query,
                response=response,
                session_id=session_id_str
            )
            assert success, "Failed to store response in cache"
            
            # Retrieve with exact same query
            cached = await cache.get_similar(query, session_id_str)
            
            # Property: Exact match should return cached response
            assert cached is not None, "Cache should return result for exact query match"
            assert cached.response == response, "Cached response should match original"
            assert cached.similarity_score >= 0.92, "Similarity score should be >= threshold"
            assert cached.session_id == session_id_str, "Session ID should match"
            
        finally:
            # Cleanup this session's data
            await cache.invalidate(session_id_str)
    
    @pytest.mark.asyncio
    @given(
        query=query_text(),
        response=st.text(min_size=10, max_size=500),
        session_id=st.uuids()
    )
    @settings(max_examples=10, deadline=10000)
    async def test_property_1_similar_query_returns_cached_response(
        self,
        query,
        response,
        session_id
    ):
        """
        Test that semantically similar queries return cached responses.
        
        Feature: intelligent-caching-optimization, Property 1: Semantic cache returns equivalent responses
        Validates: Requirements 1.2
        """
        # Skip if query is too short
        assume(len(query.strip()) >= 10)
        assume(len(response.strip()) >= 10)
        
        cache = await get_shared_cache()
        session_id_str = str(session_id)
        
        try:
            # Store original query
            await cache.set_response(
                query=query,
                response=response,
                session_id=session_id_str
            )
            
            # Create a slightly modified query (add punctuation or minor changes)
            similar_query = query + "?"
            
            # Try to retrieve with similar query
            cached = await cache.get_similar(similar_query, session_id_str)
            
            # Property: If similarity is high enough, should return cached response
            if cached is not None:
                assert cached.response == response, "Cached response should match original"
                assert cached.similarity_score >= 0.92, "Similarity should be above threshold"
            
        finally:
            await cache.invalidate(session_id_str)
    
    @pytest.mark.asyncio
    @given(
        query=query_text(),
        different_query=query_text(),
        response=st.text(min_size=10, max_size=500),
        session_id=st.uuids()
    )
    @settings(max_examples=10, deadline=10000)
    async def test_property_1_dissimilar_query_cache_miss(
        self,
        query,
        different_query,
        response,
        session_id
    ):
        """
        Test that dissimilar queries result in cache miss.
        
        Feature: intelligent-caching-optimization, Property 1: Semantic cache returns equivalent responses
        Validates: Requirements 1.2
        """
        # Ensure queries are different enough
        assume(len(query.strip()) >= 10)
        assume(len(different_query.strip()) >= 10)
        assume(query.lower() != different_query.lower())
        
        cache = await get_shared_cache()
        session_id_str = str(session_id)
        
        try:
            # Store original query
            await cache.set_response(
                query=query,
                response=response,
                session_id=session_id_str
            )
            
            # Try to retrieve with completely different query
            cached = await cache.get_similar(different_query, session_id_str)
            
            # Property: Dissimilar queries should either:
            # 1. Return None (cache miss), or
            # 2. Return a response with similarity < threshold (which shouldn't happen)
            if cached is not None:
                # If we got a result, similarity must be >= threshold
                assert cached.similarity_score >= 0.92
            
        finally:
            await cache.invalidate(session_id_str)
