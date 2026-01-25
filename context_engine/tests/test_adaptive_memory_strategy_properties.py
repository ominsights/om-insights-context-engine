# context_engine/tests/test_adaptive_memory_strategy_properties.py
"""
Property-based tests for AdaptiveMemoryStrategy.

Feature: intelligent-caching-optimization
Property 11: Adaptive strategy selects correctly
Validates: Requirements 8.1, 8.2
"""

import pytest
from hypothesis import given, settings, strategies as st, HealthCheck
from datetime import timedelta

from context_engine.memory.adaptive_memory_strategy import AdaptiveMemoryStrategy
from context_engine.memory.session_memory.inmemory_session_memory_store import InMemorySessionMemoryStore
from context_engine.memory.session_memory.redis_session_memory_store import RedisSessionMemoryStore


# Mock Redis client for testing
class MockRedisClient:
    """Mock Redis client for testing without actual Redis connection."""
    
    def __init__(self):
        self.data = {}
    
    def pipeline(self):
        return MockPipeline(self)
    
    def delete(self, *keys):
        for key in keys:
            self.data.pop(key, None)
    
    def lrange(self, key, start, end):
        return self.data.get(key, [])
    
    def hgetall(self, key):
        return self.data.get(key, {})


class MockPipeline:
    """Mock Redis pipeline for testing."""
    
    def __init__(self, client):
        self.client = client
        self.commands = []
    
    def lrange(self, key, start, end):
        self.commands.append(('lrange', key, start, end))
        return self
    
    def hgetall(self, key):
        self.commands.append(('hgetall', key))
        return self
    
    def delete(self, key):
        self.commands.append(('delete', key))
        return self
    
    def rpush(self, key, *values):
        self.commands.append(('rpush', key, values))
        return self
    
    def hset(self, key, mapping=None, **kwargs):
        self.commands.append(('hset', key, mapping or kwargs))
        return self
    
    def expire(self, key, seconds):
        self.commands.append(('expire', key, seconds))
        return self
    
    def ltrim(self, key, start, end):
        self.commands.append(('ltrim', key, start, end))
        return self
    
    def execute(self):
        results = []
        for cmd in self.commands:
            if cmd[0] == 'lrange':
                results.append(self.client.data.get(cmd[1], []))
            elif cmd[0] == 'hgetall':
                results.append(self.client.data.get(cmd[1], {}))
            else:
                results.append(None)
        self.commands = []
        return results


@pytest.fixture
def mock_redis_client():
    """Provide a mock Redis client for testing."""
    return MockRedisClient()


@pytest.fixture
def inmemory_store():
    """Provide an in-memory session store."""
    return InMemorySessionMemoryStore(
        ttl_seconds=3600,
        max_messages=50,
        start_background_gc=False  # Disable GC for tests
    )


@pytest.fixture
def redis_store(mock_redis_client):
    """Provide a Redis session store with mock client."""
    return RedisSessionMemoryStore(
        redis_client=mock_redis_client,
        ttl_seconds=86400,
        max_messages=50
    )


@pytest.fixture
def adaptive_strategy(redis_store, inmemory_store):
    """Provide an adaptive memory strategy."""
    return AdaptiveMemoryStrategy(
        redis_store=redis_store,
        inmemory_store=inmemory_store,
        turn_threshold=5,
        archive_after_minutes=30
    )


# Property 11: Adaptive strategy selects correctly
# For any conversation with fewer than 5 turns, the adaptive strategy should select
# in-memory storage; for conversations with 5 or more turns, it should select Redis storage.

@given(
    session_id=st.text(min_size=1, max_size=50),
    turn_count=st.integers(min_value=0, max_value=3)
)
@settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_property_short_conversations_use_inmemory(
    adaptive_strategy,
    inmemory_store,
    session_id,
    turn_count
):
    """
    Feature: intelligent-caching-optimization, Property 11: Adaptive strategy selects correctly
    
    Property: For any conversation with fewer than 5 turns (turn_threshold),
    the adaptive strategy should select in-memory storage.
    
    Validates: Requirements 8.1, 8.2
    """
    # Select store based on turn count
    selected_store = adaptive_strategy.select_store(
        session_id=session_id,
        turn_count=turn_count,
        conversation_age=None
    )
    
    # Verify in-memory store is selected for short conversations
    assert selected_store is inmemory_store, (
        f"Expected in-memory store for turn_count={turn_count} < 5, "
        f"but got {selected_store.__class__.__name__}"
    )


@given(
    session_id=st.text(min_size=1, max_size=50),
    turn_count=st.integers(min_value=5, max_value=100)
)
@settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_property_long_conversations_use_redis(
    adaptive_strategy,
    redis_store,
    session_id,
    turn_count
):
    """
    Feature: intelligent-caching-optimization, Property 11: Adaptive strategy selects correctly
    
    Property: For any conversation with 5 or more turns (>= turn_threshold),
    the adaptive strategy should select Redis storage.
    
    Validates: Requirements 8.1, 8.2
    """
    # Select store based on turn count
    selected_store = adaptive_strategy.select_store(
        session_id=session_id,
        turn_count=turn_count,
        conversation_age=None
    )
    
    # Verify Redis store is selected for long conversations
    assert selected_store is redis_store, (
        f"Expected Redis store for turn_count={turn_count} >= 5, "
        f"but got {selected_store.__class__.__name__}"
    )


@given(
    session_id=st.text(min_size=1, max_size=50),
    turn_count=st.integers(min_value=0, max_value=100)
)
@settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_property_threshold_boundary(
    adaptive_strategy,
    inmemory_store,
    redis_store,
    session_id,
    turn_count
):
    """
    Feature: intelligent-caching-optimization, Property 11: Adaptive strategy selects correctly
    
    Property: The adaptive strategy should consistently select the correct store
    based on the turn threshold boundary (< 5 = inmemory, >= 5 = redis).
    
    Validates: Requirements 8.1, 8.2
    """
    # Select store based on turn count
    selected_store = adaptive_strategy.select_store(
        session_id=session_id,
        turn_count=turn_count,
        conversation_age=None
    )
    
    # Verify correct store based on threshold
    if turn_count < 5:
        assert selected_store is inmemory_store, (
            f"Expected in-memory store for turn_count={turn_count} < 5"
        )
    else:
        assert selected_store is redis_store, (
            f"Expected Redis store for turn_count={turn_count} >= 5"
        )


@given(
    session_id=st.text(min_size=1, max_size=50),
    turn_count=st.integers(min_value=0, max_value=100),
    conversation_age_minutes=st.integers(min_value=0, max_value=120)
)
@settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_property_store_selection_independent_of_age(
    adaptive_strategy,
    inmemory_store,
    redis_store,
    session_id,
    turn_count,
    conversation_age_minutes
):
    """
    Feature: intelligent-caching-optimization, Property 11: Adaptive strategy selects correctly
    
    Property: Store selection should be based solely on turn count,
    not conversation age (age is only used for archiving decisions).
    
    Validates: Requirements 8.1, 8.2
    """
    conversation_age = timedelta(minutes=conversation_age_minutes)
    
    # Select store with conversation age
    selected_store = adaptive_strategy.select_store(
        session_id=session_id,
        turn_count=turn_count,
        conversation_age=conversation_age
    )
    
    # Verify store selection is based on turn count, not age
    if turn_count < 5:
        assert selected_store is inmemory_store, (
            f"Store selection should be based on turn_count={turn_count}, "
            f"not conversation_age={conversation_age_minutes}min"
        )
    else:
        assert selected_store is redis_store, (
            f"Store selection should be based on turn_count={turn_count}, "
            f"not conversation_age={conversation_age_minutes}min"
        )
