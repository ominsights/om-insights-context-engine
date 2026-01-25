# context_engine/tests/test_adaptive_memory_strategy_unit.py
"""
Unit tests for AdaptiveMemoryStrategy.

Tests store selection logic, migration triggers, and MongoDB query skipping.
"""

import pytest
from datetime import timedelta
from context_engine.memory.adaptive_memory_strategy import AdaptiveMemoryStrategy
from context_engine.memory.session_memory.inmemory_session_memory_store import InMemorySessionMemoryStore
from context_engine.memory.session_memory.redis_session_memory_store import RedisSessionMemoryStore
from context_engine.models.session import SessionContext, ChatMessage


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
        return len(keys)
    
    def lrange(self, key, start, end):
        items = self.data.get(key, [])
        if not items:
            return []
        # Handle negative indices
        if start < 0:
            start = max(0, len(items) + start)
        if end < 0:
            end = len(items) + end + 1
        else:
            end = end + 1
        return items[start:end]
    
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
                items = self.client.data.get(cmd[1], [])
                start, end = cmd[2], cmd[3]
                if not items:
                    results.append([])
                else:
                    # Handle negative indices
                    if start < 0:
                        start = max(0, len(items) + start)
                    if end < 0:
                        end = len(items) + end + 1
                    else:
                        end = end + 1
                    results.append(items[start:end])
            elif cmd[0] == 'hgetall':
                results.append(self.client.data.get(cmd[1], {}))
            elif cmd[0] == 'delete':
                self.client.data.pop(cmd[1], None)
                results.append(1)
            elif cmd[0] == 'rpush':
                key, values = cmd[1], cmd[2]
                if key not in self.client.data:
                    self.client.data[key] = []
                self.client.data[key].extend(values)
                results.append(len(self.client.data[key]))
            elif cmd[0] == 'hset':
                key, mapping = cmd[1], cmd[2]
                if key not in self.client.data:
                    self.client.data[key] = {}
                self.client.data[key].update(mapping)
                results.append(len(mapping))
            elif cmd[0] == 'ltrim':
                key, start, end = cmd[1], cmd[2], cmd[3]
                if key in self.client.data:
                    items = self.client.data[key]
                    if start < 0:
                        start = max(0, len(items) + start)
                    if end < 0:
                        end = len(items) + end + 1
                    else:
                        end = end + 1
                    self.client.data[key] = items[start:end]
                results.append(True)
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


# Test store selection logic
def test_select_store_short_conversation(adaptive_strategy, inmemory_store):
    """Test that short conversations (< 5 turns) use in-memory store."""
    selected_store = adaptive_strategy.select_store(
        session_id="test_session",
        turn_count=3,
        conversation_age=None
    )
    assert selected_store is inmemory_store


def test_select_store_long_conversation(adaptive_strategy, redis_store):
    """Test that long conversations (>= 5 turns) use Redis store."""
    selected_store = adaptive_strategy.select_store(
        session_id="test_session",
        turn_count=5,
        conversation_age=None
    )
    assert selected_store is redis_store


def test_select_store_threshold_boundary(adaptive_strategy, inmemory_store, redis_store):
    """Test store selection at the threshold boundary."""
    # Just below threshold
    selected_store = adaptive_strategy.select_store(
        session_id="test_session",
        turn_count=4,
        conversation_age=None
    )
    assert selected_store is inmemory_store
    
    # At threshold
    selected_store = adaptive_strategy.select_store(
        session_id="test_session",
        turn_count=5,
        conversation_age=None
    )
    assert selected_store is redis_store


# Test migration triggers
@pytest.mark.asyncio
async def test_migrate_from_inmemory_to_redis(adaptive_strategy, inmemory_store, redis_store):
    """Test migration from in-memory to Redis store."""
    business_id = "test_business"
    session_id = "test_session"
    
    # Create a session in in-memory store
    context = SessionContext(
        business_id=business_id,
        session_id=session_id,
        history=[
            ChatMessage(role="human", content="Hello", meta={}),
            ChatMessage(role="ai", content="Hi there!", meta={})
        ],
        meta={"turn_count": 5}
    )
    inmemory_store.save_context(context)
    
    # Verify context exists in source store
    loaded_context = inmemory_store.load_context(business_id, session_id)
    assert loaded_context is not None
    assert len(loaded_context.history) == 2
    
    # Perform migration
    migrated = await adaptive_strategy.migrate_if_needed(
        business_id=business_id,
        session_id=session_id,
        from_store=inmemory_store,
        to_store=redis_store
    )
    
    # Verify migration occurred
    assert migrated is True
    
    # Verify context was removed from source store
    source_context = inmemory_store.load_context(business_id, session_id)
    assert source_context is None
    
    # Verify context exists in destination store
    dest_context = redis_store.load_context(business_id, session_id)
    assert dest_context is not None
    assert len(dest_context.history) == 2
    assert dest_context.history[0].content == "Hello"


@pytest.mark.asyncio
async def test_migrate_no_context(adaptive_strategy, inmemory_store, redis_store):
    """Test migration when no context exists in source store."""
    business_id = "test_business"
    session_id = "nonexistent_session"
    
    # Attempt migration with no context
    migrated = await adaptive_strategy.migrate_if_needed(
        business_id=business_id,
        session_id=session_id,
        from_store=inmemory_store,
        to_store=redis_store
    )
    
    # Verify migration did not occur
    assert migrated is False


@pytest.mark.asyncio
async def test_migrate_same_store(adaptive_strategy, inmemory_store):
    """Test that migration is skipped when from_store and to_store are the same."""
    business_id = "test_business"
    session_id = "test_session"
    
    # Attempt migration with same store
    migrated = await adaptive_strategy.migrate_if_needed(
        business_id=business_id,
        session_id=session_id,
        from_store=inmemory_store,
        to_store=inmemory_store
    )
    
    # Verify migration was skipped
    assert migrated is False


# Test archiving logic
def test_should_archive_inactive_conversation(adaptive_strategy):
    """Test that inactive conversations should be archived."""
    # Conversation inactive for 31 minutes (> 30 minute threshold)
    conversation_age = timedelta(minutes=31)
    should_archive = adaptive_strategy.should_archive(conversation_age)
    assert should_archive is True


def test_should_not_archive_active_conversation(adaptive_strategy):
    """Test that active conversations should not be archived."""
    # Conversation inactive for 29 minutes (< 30 minute threshold)
    conversation_age = timedelta(minutes=29)
    should_archive = adaptive_strategy.should_archive(conversation_age)
    assert should_archive is False


def test_should_archive_at_threshold(adaptive_strategy):
    """Test archiving at the exact threshold."""
    # Conversation inactive for exactly 30 minutes
    conversation_age = timedelta(minutes=30)
    should_archive = adaptive_strategy.should_archive(conversation_age)
    assert should_archive is True


# Test tracking
def test_get_current_store_after_migration(adaptive_strategy, inmemory_store, redis_store):
    """Test that current store is tracked after migration."""
    business_id = "test_business"
    session_id = "test_session"
    
    # Initially, no store is tracked
    current_store = adaptive_strategy.get_current_store(business_id, session_id)
    assert current_store is None
    
    # Simulate migration tracking by directly updating the map
    adaptive_strategy._session_store_map[(business_id, session_id)] = "redis"
    
    # Verify tracking
    current_store = adaptive_strategy.get_current_store(business_id, session_id)
    assert current_store == "redis"


def test_store_selection_with_conversation_age(adaptive_strategy, inmemory_store, redis_store):
    """Test that store selection is based on turn count, not age."""
    # Short conversation but old age
    selected_store = adaptive_strategy.select_store(
        session_id="test_session",
        turn_count=2,
        conversation_age=timedelta(hours=5)
    )
    assert selected_store is inmemory_store
    
    # Long conversation but young age
    selected_store = adaptive_strategy.select_store(
        session_id="test_session",
        turn_count=10,
        conversation_age=timedelta(minutes=5)
    )
    assert selected_store is redis_store
