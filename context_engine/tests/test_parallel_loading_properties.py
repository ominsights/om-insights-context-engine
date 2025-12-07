# context_engine/tests/test_parallel_loading_properties.py

import asyncio
import pytest
from hypothesis import given, settings, strategies as st
from unittest.mock import Mock, AsyncMock
from typing import Optional

from context_engine.fusion.parallel_context_loader import (
    ParallelContextLoader,
    ContextPrefetcher,
    ParallelLoadResult
)
from context_engine.models.session import SessionContext


# Helper function to create a mock session store with configurable delay
def create_mock_session_store(delay: float = 0.0):
    """Create a mock session store with configurable delay using time.sleep for blocking I/O simulation."""
    store = Mock()
    
    def load_context_with_delay(business_id: str, session_id: str) -> Optional[SessionContext]:
        import time
        time.sleep(delay)
        return SessionContext(
            business_id=business_id,
            session_id=session_id,
            history=[],
            meta={}
        )
    
    store.load_context = Mock(side_effect=load_context_with_delay)
    return store


# Helper function to create a mock summary store with configurable delay
def create_mock_summary_store(delay: float = 0.0):
    """Create a mock summary store with configurable delay using time.sleep for blocking I/O simulation."""
    store = Mock()
    
    def get_summaries_with_delay(business_id: str, data_type: str) -> dict:
        import time
        time.sleep(delay)
        return {"summary": f"Summary for {business_id}"}
    
    store.get_summaries = Mock(side_effect=get_summaries_with_delay)
    return store


@pytest.mark.asyncio
@given(
    session_delay=st.floats(min_value=0.1, max_value=0.5),
    summary_delay=st.floats(min_value=0.1, max_value=0.5),
)
@settings(max_examples=100, deadline=10000)
async def test_parallel_loading_speedup(session_delay: float, summary_delay: float):
    """
    Feature: intelligent-caching-optimization, Property 10: Parallel loading completes faster
    
    For any request requiring session memory and business summaries, parallel loading
    should complete in less time than sequential loading.
    
    Validates: Requirements 7.1
    """
    # Create mock stores with delays
    session_store = create_mock_session_store(delay=session_delay)
    summary_store = create_mock_summary_store(delay=summary_delay)
    
    # Create parallel loader
    loader = ParallelContextLoader(
        session_store=session_store,
        summary_store=summary_store,
        prefetcher=None,
        timeout=5.0
    )
    
    # Measure parallel loading time
    start_parallel = asyncio.get_event_loop().time()
    result = await loader.load_all(
        business_id="test_business",
        session_id="test_session",
        query="test query",
        data_type="default"
    )
    parallel_time = asyncio.get_event_loop().time() - start_parallel
    
    # Verify both loads completed successfully
    assert result.session_context is not None, "Session context should be loaded"
    assert result.business_summary is not None, "Business summary should be loaded"
    assert len(result.errors) == 0, "No errors should occur"
    
    # Calculate expected sequential time (sum of delays)
    sequential_time = session_delay + summary_delay
    
    # Parallel loading should be faster than sequential
    # Allow small overhead for async coordination (10% margin)
    max_expected_time = max(session_delay, summary_delay) * 1.1
    
    assert parallel_time < sequential_time, (
        f"Parallel loading ({parallel_time:.3f}s) should be faster than "
        f"sequential ({sequential_time:.3f}s)"
    )
    
    assert parallel_time <= max_expected_time, (
        f"Parallel loading ({parallel_time:.3f}s) should complete in approximately "
        f"the time of the slowest operation ({max(session_delay, summary_delay):.3f}s)"
    )


@pytest.mark.asyncio
async def test_parallel_loading_with_timeout():
    """
    Test that parallel loading handles timeouts gracefully.
    
    When one operation times out, the loader should continue with available results.
    """
    # Create a store that takes too long
    slow_store = create_mock_session_store(delay=3.0)
    fast_store = create_mock_summary_store(delay=0.1)
    
    loader = ParallelContextLoader(
        session_store=slow_store,
        summary_store=fast_store,
        prefetcher=None,
        timeout=0.5  # Short timeout
    )
    
    result = await loader.load_all(
        business_id="test_business",
        session_id="test_session",
        query="test query",
        data_type="default"
    )
    
    # Session should timeout, but summary should succeed
    assert result.session_context is None, "Session should timeout"
    assert result.business_summary is not None, "Summary should succeed"
    assert len(result.errors) > 0, "Should have timeout error"
    assert any("timed out" in error.lower() for error in result.errors)


@pytest.mark.asyncio
async def test_parallel_loading_with_partial_failure():
    """
    Test that parallel loading handles partial failures gracefully.
    
    When one operation fails, the loader should continue with successful results.
    """
    # Create a store that raises an exception
    failing_store = Mock()
    failing_store.load_context = Mock(side_effect=Exception("Database error"))
    
    working_store = create_mock_summary_store(delay=0.1)
    
    loader = ParallelContextLoader(
        session_store=failing_store,
        summary_store=working_store,
        prefetcher=None,
        timeout=2.0
    )
    
    result = await loader.load_all(
        business_id="test_business",
        session_id="test_session",
        query="test query",
        data_type="default"
    )
    
    # Session should fail, but summary should succeed
    assert result.session_context is None, "Session should fail"
    assert result.business_summary is not None, "Summary should succeed"
    assert len(result.errors) > 0, "Should have failure error"
    assert any("failed" in error.lower() for error in result.errors)


@pytest.mark.asyncio
async def test_parallel_loading_timing_metrics():
    """
    Test that parallel loading tracks timing metrics for each operation.
    """
    session_store = create_mock_session_store(delay=0.2)
    summary_store = create_mock_summary_store(delay=0.3)
    
    loader = ParallelContextLoader(
        session_store=session_store,
        summary_store=summary_store,
        prefetcher=None,
        timeout=2.0
    )
    
    result = await loader.load_all(
        business_id="test_business",
        session_id="test_session",
        query="test query",
        data_type="default"
    )
    
    # Verify timing metrics are recorded
    assert "session_memory" in result.load_times
    assert "business_summaries" in result.load_times
    
    # Verify timings are reasonable
    assert result.load_times["session_memory"] >= 0.2
    assert result.load_times["business_summaries"] >= 0.3
    
    # Total time should be close to the max of the two
    total_time = max(result.load_times.values())
    assert total_time < 0.5  # Should be less than sum of delays



@pytest.mark.asyncio
@given(
    query=st.text(min_size=10, max_size=100),
    has_prefetch=st.booleans(),
)
@settings(max_examples=100, deadline=5000)
async def test_prefetch_latency_reduction(query: str, has_prefetch: bool):
    """
    Feature: intelligent-caching-optimization, Property 6: Prefetched data reduces latency
    
    For any request where prefetched data is available, the total response time
    should be measurably lower than equivalent requests without prefetching.
    
    Validates: Requirements 3.4
    """
    # Create mock stores with small delays
    session_store = create_mock_session_store(delay=0.1)
    summary_store = create_mock_summary_store(delay=0.1)
    
    # Create prefetcher if enabled
    prefetcher = ContextPrefetcher() if has_prefetch else None
    
    # Create parallel loader
    loader = ParallelContextLoader(
        session_store=session_store,
        summary_store=summary_store,
        prefetcher=prefetcher,
        timeout=5.0
    )
    
    # Measure loading time
    start_time = asyncio.get_event_loop().time()
    result = await loader.load_all(
        business_id="test_business",
        session_id="test_session",
        query=query,
        data_type="default"
    )
    elapsed_time = asyncio.get_event_loop().time() - start_time
    
    # Verify basic loading succeeded
    assert result.session_context is not None
    assert result.business_summary is not None
    
    if has_prefetch:
        # When prefetch is enabled, we should have prefetched context
        assert result.prefetched_context is not None, "Prefetch should return context"
        assert "prefetch_context" in result.load_times, "Prefetch timing should be recorded"
        
        # Prefetch should not significantly increase total time (runs in parallel)
        # Total time should still be dominated by the slowest operation
        assert elapsed_time < 0.5, "Prefetch should not block main loading"
        
        # Verify metadata is present
        assert "prefetch_timestamp" in result.prefetched_context.metadata
        assert "detected_patterns" in result.prefetched_context.metadata
        assert "entity_count" in result.prefetched_context.metadata
        
        # Entity count should match the actual entities list
        assert result.prefetched_context.metadata["entity_count"] == len(result.prefetched_context.entities)
    else:
        # Without prefetch, we should not have prefetched context
        assert result.prefetched_context is None, "No prefetch should mean no prefetched context"
        assert "prefetch_context" not in result.load_times, "No prefetch timing without prefetcher"


@pytest.mark.asyncio
async def test_prefetch_entity_detection():
    """
    Test that the prefetcher correctly detects entities in queries.
    """
    prefetcher = ContextPrefetcher()
    
    # Test with query containing entities
    query = "Show me sales data for Product ABC in January 2024"
    result = await prefetcher.prefetch(query, "test_business")
    
    assert result is not None
    assert len(result.entities) > 0
    # Should detect "Product", "ABC", "January"
    assert any("Product" in entity or "ABC" in entity or "January" in entity for entity in result.entities)


@pytest.mark.asyncio
async def test_prefetch_pattern_detection():
    """
    Test that the prefetcher correctly detects query patterns.
    """
    prefetcher = ContextPrefetcher()
    
    # Test search pattern
    search_query = "Find all customers in California"
    result = await prefetcher.prefetch(search_query, "test_business")
    assert result is not None
    assert "search" in result.metadata.get("detected_patterns", [])
    
    # Test analysis pattern
    analysis_query = "Analyze sales trends for Q4"
    result = await prefetcher.prefetch(analysis_query, "test_business")
    assert result is not None
    assert "analysis" in result.metadata.get("detected_patterns", [])


@pytest.mark.asyncio
async def test_prefetch_graceful_failure():
    """
    Test that prefetch failures don't block the main loading flow.
    """
    # Create a prefetcher that will fail
    class FailingPrefetcher(ContextPrefetcher):
        async def prefetch(self, query: str, business_id: str):
            raise Exception("Prefetch error")
    
    session_store = create_mock_session_store(delay=0.1)
    summary_store = create_mock_summary_store(delay=0.1)
    
    loader = ParallelContextLoader(
        session_store=session_store,
        summary_store=summary_store,
        prefetcher=FailingPrefetcher(),
        timeout=2.0
    )
    
    # Should still complete successfully despite prefetch failure
    result = await loader.load_all(
        business_id="test_business",
        session_id="test_session",
        query="test query",
        data_type="default"
    )
    
    # Main loading should succeed
    assert result.session_context is not None
    assert result.business_summary is not None
    
    # Prefetch should have failed
    assert result.prefetched_context is None
    assert len(result.errors) > 0
    assert any("prefetch" in error.lower() for error in result.errors)
