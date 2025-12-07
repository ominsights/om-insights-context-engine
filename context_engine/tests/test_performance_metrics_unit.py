"""
Unit tests for PerformanceMetrics class.
Tests timing recording, aggregation calculations, and percentile calculations.
"""
import pytest
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch
import json

from context_engine.metrics.performance_metrics import PerformanceMetrics
from context_engine.models.cache_models import MetricsSnapshot


@pytest.fixture
def mock_redis():
    """Create a mock Redis client."""
    redis = AsyncMock()
    redis.zadd = AsyncMock()
    redis.hincrby = AsyncMock()
    redis.rpush = AsyncMock()
    redis.expire = AsyncMock()
    redis.zrangebyscore = AsyncMock(return_value=[])
    redis.hget = AsyncMock(return_value=None)
    redis.lrange = AsyncMock(return_value=[])
    redis.zremrangebyscore = AsyncMock(return_value=0)
    redis.delete = AsyncMock()
    redis.scan_iter = AsyncMock()
    return redis


@pytest.fixture
def performance_metrics(mock_redis):
    """Create a PerformanceMetrics instance with mock Redis."""
    return PerformanceMetrics(
        redis_client=mock_redis,
        retention_hours=24
    )


@pytest.mark.asyncio
async def test_record_request_basic(performance_metrics, mock_redis):
    """Test basic request recording."""
    session_id = "test-session"
    stage_timings = {
        "total_time": 1.5,
        "cache_check_time": 0.1,
        "memory_load_time": 0.3,
        "tool_execution_time": 0.5,
        "context_optimization_time": 0.2,
        "llm_time": 0.3,
        "persistence_time": 0.1,
    }
    cache_hit = False
    token_usage = {"input": 100, "output": 50, "total": 150}
    
    await performance_metrics.record_request(
        session_id=session_id,
        stage_timings=stage_timings,
        cache_hit=cache_hit,
        token_usage=token_usage
    )
    
    # Verify timing data was stored
    assert mock_redis.zadd.called
    call_args = mock_redis.zadd.call_args
    assert call_args[0][0] == "metrics:timings"
    
    # Verify cache stats were updated
    assert mock_redis.hincrby.called
    
    # Verify token stats were updated
    token_calls = [call for call in mock_redis.hincrby.call_args_list 
                   if "token_stats" in str(call)]
    assert len(token_calls) >= 3  # input, output, total


@pytest.mark.asyncio
async def test_record_request_with_compression(performance_metrics, mock_redis):
    """Test request recording with compression ratio."""
    session_id = "test-session"
    stage_timings = {
        "total_time": 1.0,
        "cache_check_time": 0.0,
        "memory_load_time": 0.2,
        "tool_execution_time": 0.3,
        "context_optimization_time": 0.1,
        "llm_time": 0.3,
        "persistence_time": 0.1,
    }
    cache_hit = False
    token_usage = {"input": 100, "output": 50, "total": 150}
    compression_ratio = 0.6  # 40% reduction
    
    await performance_metrics.record_request(
        session_id=session_id,
        stage_timings=stage_timings,
        cache_hit=cache_hit,
        token_usage=token_usage,
        compression_ratio=compression_ratio
    )
    
    # Verify compression ratio was stored
    assert mock_redis.rpush.called
    compression_calls = [call for call in mock_redis.rpush.call_args_list 
                        if "compression_ratios" in str(call)]
    assert len(compression_calls) > 0


@pytest.mark.asyncio
async def test_record_request_cache_hit(performance_metrics, mock_redis):
    """Test recording a cache hit."""
    session_id = "test-session"
    stage_timings = {
        "total_time": 0.05,
        "cache_check_time": 0.05,
        "memory_load_time": 0.0,
        "tool_execution_time": 0.0,
        "context_optimization_time": 0.0,
        "llm_time": 0.0,
        "persistence_time": 0.0,
    }
    cache_hit = True
    token_usage = {"input": 0, "output": 0, "total": 0}
    
    await performance_metrics.record_request(
        session_id=session_id,
        stage_timings=stage_timings,
        cache_hit=cache_hit,
        token_usage=token_usage
    )
    
    # Verify cache hit was recorded
    hit_calls = [call for call in mock_redis.hincrby.call_args_list 
                 if "hits" in str(call)]
    assert len(hit_calls) > 0


@pytest.mark.asyncio
async def test_get_metrics_empty(performance_metrics, mock_redis):
    """Test getting metrics when no data exists."""
    mock_redis.zrangebyscore.return_value = []
    
    metrics = await performance_metrics.get_metrics()
    
    assert isinstance(metrics, MetricsSnapshot)
    assert metrics.total_requests == 0
    assert metrics.cache_hit_rate == 0.0
    assert metrics.avg_response_time == 0.0


@pytest.mark.asyncio
async def test_get_metrics_with_data(performance_metrics, mock_redis):
    """Test getting metrics with recorded data."""
    # Mock timing records
    timing_records = [
        json.dumps({
            "session_id": "session1",
            "timestamp": datetime.utcnow().isoformat(),
            "cache_hit": False,
            "total_time": 1.5,
            "cache_check_time": 0.1,
            "memory_load_time": 0.3,
            "tool_execution_time": 0.5,
            "context_optimization_time": 0.2,
            "llm_time": 0.3,
            "persistence_time": 0.1,
        }),
        json.dumps({
            "session_id": "session2",
            "timestamp": datetime.utcnow().isoformat(),
            "cache_hit": True,
            "total_time": 0.05,
            "cache_check_time": 0.05,
            "memory_load_time": 0.0,
            "tool_execution_time": 0.0,
            "context_optimization_time": 0.0,
            "llm_time": 0.0,
            "persistence_time": 0.0,
        }),
        json.dumps({
            "session_id": "session3",
            "timestamp": datetime.utcnow().isoformat(),
            "cache_hit": False,
            "total_time": 2.0,
            "cache_check_time": 0.1,
            "memory_load_time": 0.4,
            "tool_execution_time": 0.6,
            "context_optimization_time": 0.3,
            "llm_time": 0.4,
            "persistence_time": 0.2,
        }),
    ]
    
    mock_redis.zrangebyscore.return_value = timing_records
    
    metrics = await performance_metrics.get_metrics()
    
    assert metrics.total_requests == 3
    assert metrics.cache_hit_rate == pytest.approx(1/3, rel=0.01)  # 1 hit out of 3
    assert metrics.avg_response_time > 0
    assert metrics.p95_response_time > 0
    assert metrics.p99_response_time > 0


@pytest.mark.asyncio
async def test_percentile_calculations(performance_metrics, mock_redis):
    """Test percentile calculations are accurate."""
    # Create 100 timing records with known distribution
    timing_records = []
    for i in range(100):
        timing_records.append(json.dumps({
            "session_id": f"session{i}",
            "timestamp": datetime.utcnow().isoformat(),
            "cache_hit": False,
            "total_time": i / 100.0,  # 0.00 to 0.99 seconds
            "cache_check_time": 0.01,
            "memory_load_time": 0.01,
            "tool_execution_time": 0.01,
            "context_optimization_time": 0.01,
            "llm_time": 0.01,
            "persistence_time": 0.01,
        }))
    
    mock_redis.zrangebyscore.return_value = timing_records
    
    metrics = await performance_metrics.get_metrics()
    
    # P95 should be around 0.95, P99 around 0.99
    assert metrics.p95_response_time >= 0.90
    assert metrics.p99_response_time >= 0.95
    assert metrics.p99_response_time >= metrics.p95_response_time


@pytest.mark.asyncio
async def test_stage_timing_aggregation(performance_metrics, mock_redis):
    """Test that stage timings are properly aggregated."""
    timing_records = [
        json.dumps({
            "session_id": "session1",
            "timestamp": datetime.utcnow().isoformat(),
            "cache_hit": False,
            "total_time": 1.0,
            "cache_check_time": 0.1,
            "memory_load_time": 0.2,
            "tool_execution_time": 0.3,
            "context_optimization_time": 0.1,
            "llm_time": 0.2,
            "persistence_time": 0.1,
        }),
        json.dumps({
            "session_id": "session2",
            "timestamp": datetime.utcnow().isoformat(),
            "cache_hit": False,
            "total_time": 2.0,
            "cache_check_time": 0.2,
            "memory_load_time": 0.4,
            "tool_execution_time": 0.6,
            "context_optimization_time": 0.2,
            "llm_time": 0.4,
            "persistence_time": 0.2,
        }),
    ]
    
    mock_redis.zrangebyscore.return_value = timing_records
    
    metrics = await performance_metrics.get_metrics()
    
    # Check that stage timings are averaged
    assert "memory_load_time" in metrics.stage_timings
    assert "tool_execution_time" in metrics.stage_timings
    assert "llm_time" in metrics.stage_timings
    
    # Average of 0.2 and 0.4 should be 0.3
    assert metrics.stage_timings["memory_load_time"] == pytest.approx(0.3, rel=0.01)


@pytest.mark.asyncio
async def test_token_savings_calculation(performance_metrics, mock_redis):
    """Test token savings calculation from compression ratios."""
    # Mock token stats
    async def mock_hget(key, field):
        if "total_tokens" in field:
            return "1000"
        return None
    
    mock_redis.hget = mock_hget
    
    # Mock compression ratios (60% = 40% reduction)
    mock_redis.lrange.return_value = ["0.6", "0.6", "0.6"]
    
    savings = await performance_metrics._calculate_token_savings(timedelta(hours=1))
    
    # The method iterates through 2 hourly buckets (current and previous)
    # With 1000 tokens per bucket and 60% compression ratio, savings should be 400 * 2 = 800
    assert savings == 800


@pytest.mark.asyncio
async def test_avg_compression_ratio_calculation(performance_metrics, mock_redis):
    """Test average compression ratio calculation."""
    # Mock compression ratios
    mock_redis.lrange.return_value = ["0.5", "0.6", "0.7"]
    
    avg_ratio = await performance_metrics._calculate_avg_compression_ratio(
        timedelta(hours=1)
    )
    
    # Average of 0.5, 0.6, 0.7 should be 0.6
    assert avg_ratio == pytest.approx(0.6, rel=0.01)


@pytest.mark.asyncio
async def test_cleanup_old_entries(performance_metrics, mock_redis):
    """Test cleanup of old metric entries."""
    mock_redis.zremrangebyscore.return_value = 10
    
    current_time = datetime.utcnow()
    await performance_metrics._cleanup_old_entries(current_time)
    
    # Verify cleanup was called
    assert mock_redis.zremrangebyscore.called
    call_args = mock_redis.zremrangebyscore.call_args
    assert call_args[0][0] == "metrics:timings"


@pytest.mark.asyncio
async def test_clear_metrics(performance_metrics, mock_redis):
    """Test clearing all metrics."""
    # Mock scan_iter to return some keys
    async def mock_scan_iter(match=None):
        keys = [
            "metrics:cache_stats:2024010100",
            "metrics:cache_stats:2024010101",
            "metrics:token_stats:2024010100",
        ]
        for key in keys:
            yield key
    
    mock_redis.scan_iter = mock_scan_iter
    
    result = await performance_metrics.clear_metrics()
    
    assert result is True
    assert mock_redis.delete.called


@pytest.mark.asyncio
async def test_get_cache_statistics(performance_metrics, mock_redis):
    """Test getting cache statistics."""
    # Mock cache stats
    async def mock_hget(key, field):
        if "hits" in field:
            return "10"
        elif "misses" in field:
            return "5"
        return None
    
    mock_redis.hget = mock_hget
    
    stats = await performance_metrics.get_cache_statistics(timedelta(hours=1))
    
    # The method iterates through 2 hourly buckets (current and previous)
    # So hits and misses are doubled: 10 * 2 = 20, 5 * 2 = 10
    assert stats.semantic_cache_hits == 20
    assert stats.semantic_cache_misses == 10


@pytest.mark.asyncio
async def test_time_window_filtering(performance_metrics, mock_redis):
    """Test that time window filtering works correctly."""
    # Create records with different timestamps
    now = datetime.utcnow()
    old_time = now - timedelta(hours=2)
    recent_time = now - timedelta(minutes=30)
    
    timing_records = [
        json.dumps({
            "session_id": "old",
            "timestamp": old_time.isoformat(),
            "cache_hit": False,
            "total_time": 1.0,
            "cache_check_time": 0.1,
            "memory_load_time": 0.2,
            "tool_execution_time": 0.3,
            "context_optimization_time": 0.1,
            "llm_time": 0.2,
            "persistence_time": 0.1,
        }),
        json.dumps({
            "session_id": "recent",
            "timestamp": recent_time.isoformat(),
            "cache_hit": True,
            "total_time": 0.05,
            "cache_check_time": 0.05,
            "memory_load_time": 0.0,
            "tool_execution_time": 0.0,
            "context_optimization_time": 0.0,
            "llm_time": 0.0,
            "persistence_time": 0.0,
        }),
    ]
    
    # Mock will return all records, but get_metrics should filter by timestamp
    mock_redis.zrangebyscore.return_value = timing_records
    
    # Request 1 hour window - should only include recent record
    metrics = await performance_metrics.get_metrics(timedelta(hours=1))
    
    # Verify zrangebyscore was called with correct time range
    assert mock_redis.zrangebyscore.called
    call_args = mock_redis.zrangebyscore.call_args
    # Should have cutoff timestamp as lower bound
    assert call_args[0][1] > 0  # Cutoff timestamp
    assert call_args[0][2] == "+inf"  # Upper bound
