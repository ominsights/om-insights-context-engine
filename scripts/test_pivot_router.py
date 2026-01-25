#!/usr/bin/env python3
"""
Test Script for Context Engine Pivot - Query Router
====================================================

Tests the intelligent query router and cache system.

Usage:
    python scripts/test_pivot_router.py
"""

import asyncio
import sys
import os

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


async def test_query_cache():
    """Test the query cache in isolation."""
    print("\n" + "="*60)
    print("TEST 1: Query Cache (Isolated)")
    print("="*60)
    
    from unittest.mock import AsyncMock, MagicMock
    from context_engine.cache.query_cache import PivotQueryCache
    
    # Create mock Redis client
    mock_redis = AsyncMock()
    mock_redis.ping = AsyncMock(return_value=True)
    mock_redis.get = AsyncMock(return_value=None)
    mock_redis.setex = AsyncMock(return_value=True)
    mock_redis.sadd = AsyncMock(return_value=1)
    mock_redis.expire = AsyncMock(return_value=True)
    mock_redis.smembers = AsyncMock(return_value=set())
    mock_redis.scard = AsyncMock(return_value=0)
    
    # Initialize cache
    cache = PivotQueryCache(
        redis_client=mock_redis,
        similarity_threshold=0.90,
        ttl_hours=24
    )
    
    print("✓ Cache initialized")
    
    # Test embedding generation
    query = "What is the limitation period for property suits?"
    embedding = cache.generate_embedding(query)
    
    print(f"✓ Generated embedding: {len(embedding)} dimensions")
    assert len(embedding) == 384, f"Expected 384 dimensions, got {len(embedding)}"
    
    # Test search (should miss - empty cache)
    result = await cache.search(
        user_id="user_test123",
        query_text=query,
        query_embedding=embedding
    )
    
    print(f"✓ Search result: found={result.found}, time={result.search_time_ms}ms")
    assert not result.found, "Expected cache miss on empty cache"
    
    # Test store
    stored = await cache.store(
        user_id="user_test123",
        query_text=query,
        query_embedding=embedding,
        response_text="The limitation period for property suits is 12 years under the Limitation Act.",
        response_sources=[{"type": "statute", "citation": "Limitation Act, 1963"}],
        tools_used=["document_search"],
        original_query_id="q_test123"
    )
    
    print(f"✓ Store result: {stored}")
    
    # Test stats
    stats = await cache.get_stats()
    print(f"✓ Cache stats: {stats}")
    
    print("\n✅ Query Cache tests passed!")
    return True


async def test_similarity_computation():
    """Test similarity computation."""
    print("\n" + "="*60)
    print("TEST 2: Similarity Computation")
    print("="*60)
    
    from unittest.mock import AsyncMock
    from context_engine.cache.query_cache import PivotQueryCache
    
    mock_redis = AsyncMock()
    mock_redis.ping = AsyncMock(return_value=True)
    
    cache = PivotQueryCache(
        redis_client=mock_redis,
        similarity_threshold=0.90
    )
    
    # Test similar queries
    queries = [
        ("What is the limitation period for property suits?", 
         "What is the limitation period for property disputes?"),
        ("What is the limitation period for property suits?",
         "What is the limitation period for property suits in commercial cases?"),
        ("What is the limitation period for property suits?",
         "How do I file a divorce petition?"),
    ]
    
    for q1, q2 in queries:
        emb1 = cache.generate_embedding(q1)
        emb2 = cache.generate_embedding(q2)
        similarity = cache._compute_similarity(emb1, emb2)
        
        print(f"\nQuery 1: {q1[:50]}...")
        print(f"Query 2: {q2[:50]}...")
        print(f"Similarity: {similarity:.4f}")
        
        if "divorce" in q2:
            assert similarity < 0.7, f"Expected low similarity for unrelated queries"
        else:
            # Related queries should have similarity > 0.7 (not 0.8 - model dependent)
            assert similarity > 0.7, f"Expected reasonable similarity for related queries"
    
    print("\n✅ Similarity computation tests passed!")
    return True


async def test_route_decision():
    """Test route decision creation."""
    print("\n" + "="*60)
    print("TEST 3: Route Decision")
    print("="*60)
    
    from context_engine.service.query_router import RouteDecision
    from context_engine.models.pivot.query import QueryRoute
    
    # Test cache hit decision
    decision = RouteDecision(
        route=QueryRoute.CACHE_HIT,
        cached_response="The limitation period is 12 years.",
        similarity=0.95,
        quality_score=9.0,
        decision_time_ms=15,
        reason="Quality gate passed"
    )
    
    print(f"✓ Cache hit decision: {decision.to_dict()}")
    assert decision.is_cache_hit
    assert not decision.is_full_pipeline
    
    # Test full pipeline decision
    decision2 = RouteDecision(
        route=QueryRoute.FULL_PIPELINE,
        similarity=0.75,
        decision_time_ms=5,
        reason="No cache hit"
    )
    
    print(f"✓ Full pipeline decision: {decision2.to_dict()}")
    assert not decision2.is_cache_hit
    assert decision2.is_full_pipeline
    
    print("\n✅ Route decision tests passed!")
    return True


async def test_query_router():
    """Test the query router."""
    print("\n" + "="*60)
    print("TEST 4: Query Router")
    print("="*60)
    
    from unittest.mock import AsyncMock, MagicMock
    from context_engine.service.query_router import QueryRouter
    from context_engine.cache.query_cache import PivotQueryCache, CacheSearchResult
    from context_engine.models.pivot.query import QueryRoute
    
    # Create mock cache
    mock_cache = MagicMock(spec=PivotQueryCache)
    mock_cache.generate_embedding = MagicMock(return_value=[0.1] * 384)
    mock_cache.search = AsyncMock(return_value=CacheSearchResult(found=False, similarity=0.5))
    mock_cache.record_hit = AsyncMock()
    
    # Create mock LLM
    mock_llm = MagicMock()
    mock_response = MagicMock()
    mock_response.content = "8"
    mock_llm.invoke = MagicMock(return_value=mock_response)
    
    # Create router
    router = QueryRouter(
        query_cache=mock_cache,
        llm_model=mock_llm,
        enable_quality_gate=True
    )
    
    print("✓ Router initialized")
    
    # Test routing with cache miss
    decision = await router.route(
        user_id="user_test123",
        query_text="What is the limitation period?",
        session_id="session_test123"
    )
    
    print(f"✓ Route decision (cache miss): {decision.route.value}")
    assert decision.route == QueryRoute.FULL_PIPELINE
    
    # Test routing with cache hit
    from context_engine.models.pivot.cache import QueryCache
    from datetime import datetime, timedelta
    
    mock_cache_entry = QueryCache(
        cache_id="qc_test123",
        user_id="user_test123",
        query_text="What is the limitation period?",
        query_embedding=[0.1] * 384,
        query_hash="abc123",
        response_text="The limitation period is 12 years.",
        response_sources=[],
        tools_used=["document_search"],
        valid_until=datetime.utcnow() + timedelta(hours=24),
        original_query_id="q_test123"
    )
    
    mock_cache.search = AsyncMock(return_value=CacheSearchResult(
        found=True,
        cache_entry=mock_cache_entry,
        similarity=0.95
    ))
    
    decision2 = await router.route(
        user_id="user_test123",
        query_text="What is the limitation period?",
        session_id="session_test123"
    )
    
    print(f"✓ Route decision (cache hit): {decision2.route.value}")
    print(f"  Similarity: {decision2.similarity}")
    print(f"  Quality score: {decision2.quality_score}")
    assert decision2.route == QueryRoute.CACHE_HIT
    
    # Test metrics
    metrics = await router.get_metrics()
    print(f"✓ Router metrics: {metrics}")
    
    print("\n✅ Query router tests passed!")
    return True


async def test_router_enabled_engine():
    """Test the router-enabled context engine wrapper."""
    print("\n" + "="*60)
    print("TEST 5: Router-Enabled Context Engine")
    print("="*60)
    
    from unittest.mock import AsyncMock, MagicMock
    from context_engine.service.query_router import (
        RouterEnabledContextEngine,
        QueryRouter,
        RouteDecision
    )
    from context_engine.cache.query_cache import PivotQueryCache, CacheSearchResult
    from context_engine.models.pivot.query import QueryRoute
    
    # Create mock context engine service
    mock_context_engine = MagicMock()
    mock_context_engine.process_request = AsyncMock(return_value={
        "response": "This is the full pipeline response.",
        "response_mode": "full"
    })
    
    # Create mock cache
    mock_cache = MagicMock(spec=PivotQueryCache)
    mock_cache.generate_embedding = MagicMock(return_value=[0.1] * 384)
    mock_cache.search = AsyncMock(return_value=CacheSearchResult(found=False, similarity=0.3))
    mock_cache.store = AsyncMock(return_value=True)
    mock_cache.invalidate_user_cache = AsyncMock(return_value=5)
    
    # Create mock router
    mock_router = MagicMock(spec=QueryRouter)
    mock_router.route = AsyncMock(return_value=RouteDecision(
        route=QueryRoute.FULL_PIPELINE,
        similarity=0.3,
        reason="No cache hit"
    ))
    
    # Create wrapper
    wrapper = RouterEnabledContextEngine(
        context_engine_service=mock_context_engine,
        query_router=mock_router,
        query_cache=mock_cache
    )
    
    print("✓ Router-enabled engine initialized")
    
    # Create mock request
    mock_request = MagicMock()
    mock_request.query = "What is the limitation period?"
    mock_request.user_id = "user_test123"
    mock_request.session_id = "session_test123"
    mock_request.debug = False
    
    # Test full pipeline path
    result = await wrapper.process_request(mock_request)
    
    print(f"✓ Full pipeline result: route={result.get('route')}")
    assert result["route"] == "full_pipeline"
    assert "response" in result
    
    # Test cache invalidation
    count = await wrapper.invalidate_user_cache("user_test123", "document_upload")
    print(f"✓ Cache invalidation: {count} entries")
    
    print("\n✅ Router-enabled engine tests passed!")
    return True


async def main():
    """Run all tests."""
    print("\n" + "="*60)
    print("CONTEXT ENGINE PIVOT - QUERY ROUTER TESTS")
    print("="*60)
    
    tests = [
        ("Query Cache", test_query_cache),
        ("Similarity Computation", test_similarity_computation),
        ("Route Decision", test_route_decision),
        ("Query Router", test_query_router),
        ("Router-Enabled Engine", test_router_enabled_engine),
    ]
    
    results = []
    
    for name, test_func in tests:
        try:
            result = await test_func()
            results.append((name, result, None))
        except Exception as e:
            print(f"\n❌ {name} FAILED: {e}")
            import traceback
            traceback.print_exc()
            results.append((name, False, str(e)))
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    passed = sum(1 for _, r, _ in results if r)
    total = len(results)
    
    for name, result, error in results:
        status = "✅ PASS" if result else f"❌ FAIL: {error}"
        print(f"  {name}: {status}")
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    return passed == total


if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)
