# context_engine/tests/test_parallel_loading_unit.py

import asyncio
import pytest
from unittest.mock import Mock, AsyncMock
from typing import Optional

from context_engine.fusion.parallel_context_loader import (
    ParallelContextLoader,
    ContextPrefetcher,
    ParallelLoadResult,
    PrefetchedContext
)
from context_engine.models.session import SessionContext


@pytest.mark.asyncio
async def test_parallel_loader_concurrent_execution():
    """
    Test that parallel loader executes operations concurrently.
    
    Validates: Requirements 7.1
    """
    # Create mock stores with delays
    session_store = Mock()
    summary_store = Mock()
    
    # Track execution order
    execution_order = []
    
    def session_load(business_id, session_id):
        import time
        execution_order.append("session_start")
        time.sleep(0.2)
        execution_order.append("session_end")
        return SessionContext(
            business_id=business_id,
            session_id=session_id,
            history=[],
            meta={}
        )
    
    def summary_load(business_id, data_type):
        import time
        execution_order.append("summary_start")
        time.sleep(0.2)
        execution_order.append("summary_end")
        return {"summary": "test"}
    
    session_store.load_context = Mock(side_effect=session_load)
    summary_store.get_summaries = Mock(side_effect=summary_load)
    
    # Create loader
    loader = ParallelContextLoader(
        session_store=session_store,
        summary_store=summary_store,
        prefetcher=None,
        timeout=5.0
    )
    
    # Execute parallel loading
    result = await loader.load_all(
        business_id="test_business",
        session_id="test_session",
        query="test query",
        data_type="default"
    )
    
    # Verify both operations completed
    assert result.session_context is not None
    assert result.business_summary is not None
    assert len(result.errors) == 0
    
    # Verify concurrent execution (both should start before either ends)
    assert "session_start" in execution_order
    assert "summary_start" in execution_order
    session_start_idx = execution_order.index("session_start")
    summary_start_idx = execution_order.index("summary_start")
    session_end_idx = execution_order.index("session_end")
    summary_end_idx = execution_order.index("summary_end")
    
    # Both should start before either ends (indicating parallel execution)
    assert min(session_start_idx, summary_start_idx) < max(session_end_idx, summary_end_idx)


@pytest.mark.asyncio
async def test_parallel_loader_timeout_handling():
    """
    Test that parallel loader handles timeouts correctly.
    
    Validates: Requirements 7.3
    """
    # Create a slow store that will timeout
    slow_store = Mock()
    
    def slow_load(business_id, session_id):
        import time
        time.sleep(3.0)  # Longer than timeout
        return SessionContext(
            business_id=business_id,
            session_id=session_id,
            history=[],
            meta={}
        )
    
    slow_store.load_context = Mock(side_effect=slow_load)
    
    # Create a fast store
    fast_store = Mock()
    fast_store.get_summaries = Mock(return_value={"summary": "test"})
    
    # Create loader with short timeout
    loader = ParallelContextLoader(
        session_store=slow_store,
        summary_store=fast_store,
        prefetcher=None,
        timeout=0.5
    )
    
    # Execute parallel loading
    result = await loader.load_all(
        business_id="test_business",
        session_id="test_session",
        query="test query",
        data_type="default"
    )
    
    # Session should timeout
    assert result.session_context is None
    assert result.business_summary is not None
    
    # Should have timeout error
    assert len(result.errors) > 0
    assert any("timed out" in error.lower() for error in result.errors)
    
    # Timing should reflect timeout
    assert "session_memory" in result.load_times
    assert result.load_times["session_memory"] >= 0.5


@pytest.mark.asyncio
async def test_parallel_loader_partial_failure():
    """
    Test that parallel loader handles partial failures gracefully.
    
    Validates: Requirements 7.4
    """
    # Create a failing store
    failing_store = Mock()
    failing_store.load_context = Mock(side_effect=Exception("Database connection error"))
    
    # Create a working store
    working_store = Mock()
    working_store.get_summaries = Mock(return_value={"summary": "test"})
    
    # Create loader
    loader = ParallelContextLoader(
        session_store=failing_store,
        summary_store=working_store,
        prefetcher=None,
        timeout=2.0
    )
    
    # Execute parallel loading
    result = await loader.load_all(
        business_id="test_business",
        session_id="test_session",
        query="test query",
        data_type="default"
    )
    
    # Session should fail, summary should succeed
    assert result.session_context is None
    assert result.business_summary is not None
    
    # Should have failure error
    assert len(result.errors) > 0
    assert any("failed" in error.lower() for error in result.errors)
    
    # Timing should be recorded for both
    assert "session_memory" in result.load_times
    assert "business_summaries" in result.load_times


@pytest.mark.asyncio
async def test_parallel_loader_with_prefetcher():
    """
    Test that parallel loader integrates with prefetcher correctly.
    """
    # Create mock stores
    session_store = Mock()
    session_store.load_context = Mock(return_value=SessionContext(
        business_id="test",
        session_id="test",
        history=[],
        meta={}
    ))
    
    summary_store = Mock()
    summary_store.get_summaries = Mock(return_value={"summary": "test"})
    
    # Create prefetcher
    prefetcher = ContextPrefetcher()
    
    # Create loader with prefetcher
    loader = ParallelContextLoader(
        session_store=session_store,
        summary_store=summary_store,
        prefetcher=prefetcher,
        timeout=2.0
    )
    
    # Execute parallel loading
    result = await loader.load_all(
        business_id="test_business",
        session_id="test_session",
        query="Show me Product ABC sales",
        data_type="default"
    )
    
    # All operations should succeed
    assert result.session_context is not None
    assert result.business_summary is not None
    assert result.prefetched_context is not None
    
    # Prefetch should have detected entities
    assert len(result.prefetched_context.entities) > 0
    
    # Should have timing for all three operations
    assert "session_memory" in result.load_times
    assert "business_summaries" in result.load_times
    assert "prefetch_context" in result.load_times


@pytest.mark.asyncio
async def test_context_prefetcher_entity_detection():
    """
    Test that context prefetcher detects entities correctly.
    """
    prefetcher = ContextPrefetcher()
    
    # Test with various entity types
    test_cases = [
        ("Show me sales for Product ABC", ["Product", "ABC"]),
        ("Analyze trends in California", ["Analyze", "California"]),
        ("Get data for 2024-01-15", ["Get", "2024-01-15"]),
        ('"exact match" and Other', ["exact match", "Other"]),
    ]
    
    for query, expected_entities in test_cases:
        result = await prefetcher.prefetch(query, "test_business")
        assert result is not None
        
        # Check that expected entities are detected
        for entity in expected_entities:
            assert any(entity in detected for detected in result.entities), \
                f"Expected entity '{entity}' not found in {result.entities}"


@pytest.mark.asyncio
async def test_context_prefetcher_pattern_detection():
    """
    Test that context prefetcher detects query patterns correctly.
    """
    prefetcher = ContextPrefetcher()
    
    # Test pattern detection
    test_cases = [
        ("Find all customers", ["search"]),
        ("Analyze sales trends", ["analysis"]),
        ("Summarize the report", ["summary"]),
        ("Show me details about Product X", ["search", "detail"]),
    ]
    
    for query, expected_patterns in test_cases:
        result = await prefetcher.prefetch(query, "test_business")
        assert result is not None
        
        detected_patterns = result.metadata.get("detected_patterns", [])
        for pattern in expected_patterns:
            assert pattern in detected_patterns, \
                f"Expected pattern '{pattern}' not found in {detected_patterns}"


@pytest.mark.asyncio
async def test_context_prefetcher_graceful_failure():
    """
    Test that context prefetcher handles errors gracefully.
    """
    # Create a prefetcher that will fail
    class FailingPrefetcher(ContextPrefetcher):
        def _detect_entities(self, query: str):
            raise Exception("Entity detection error")
    
    prefetcher = FailingPrefetcher()
    
    # Should return None on failure, not raise exception
    result = await prefetcher.prefetch("test query", "test_business")
    assert result is None


@pytest.mark.asyncio
async def test_parallel_loader_load_times_accuracy():
    """
    Test that parallel loader accurately tracks load times.
    """
    # Create stores with known delays
    session_store = Mock()
    summary_store = Mock()
    
    def session_load(business_id, session_id):
        import time
        time.sleep(0.15)
        return SessionContext(
            business_id=business_id,
            session_id=session_id,
            history=[],
            meta={}
        )
    
    def summary_load(business_id, data_type):
        import time
        time.sleep(0.25)
        return {"summary": "test"}
    
    session_store.load_context = Mock(side_effect=session_load)
    summary_store.get_summaries = Mock(side_effect=summary_load)
    
    # Create loader
    loader = ParallelContextLoader(
        session_store=session_store,
        summary_store=summary_store,
        prefetcher=None,
        timeout=5.0
    )
    
    # Execute parallel loading
    result = await loader.load_all(
        business_id="test_business",
        session_id="test_session",
        query="test query",
        data_type="default"
    )
    
    # Verify timing accuracy (with small margin for overhead)
    assert result.load_times["session_memory"] >= 0.15
    assert result.load_times["session_memory"] < 0.20
    assert result.load_times["business_summaries"] >= 0.25
    assert result.load_times["business_summaries"] < 0.30


@pytest.mark.asyncio
async def test_parallel_loader_empty_results():
    """
    Test that parallel loader handles empty/None results correctly.
    """
    # Create stores that return None
    session_store = Mock()
    session_store.load_context = Mock(return_value=None)
    
    summary_store = Mock()
    summary_store.get_summaries = Mock(return_value=None)
    
    # Create loader
    loader = ParallelContextLoader(
        session_store=session_store,
        summary_store=summary_store,
        prefetcher=None,
        timeout=2.0
    )
    
    # Execute parallel loading
    result = await loader.load_all(
        business_id="test_business",
        session_id="test_session",
        query="test query",
        data_type="default"
    )
    
    # Should handle None results gracefully
    assert result.session_context is None
    assert result.business_summary is None
    assert len(result.errors) == 0  # None is not an error, just no data
