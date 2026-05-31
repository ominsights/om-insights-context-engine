from context_engine.di.infra.memory_store_factory import (
    provide_async_redis_client,
    provide_record_context_memory_store,
    provide_session_memory_store,
)
from context_engine.memory.record_context import (
    InMemoryRecordContextMemoryStore,
    RedisRecordContextMemoryStore,
)
from context_engine.memory.session_memory.inmemory_session_memory_store import InMemorySessionMemoryStore
from context_engine.memory.session_memory.redis_session_memory_store import RedisSessionMemoryStore


class _FakeCore:
    def __init__(self):
        self.sync_redis = object()
        self.async_redis = object()

    def redis_client(self):
        return self.sync_redis

    def async_redis_client(self):
        return self.async_redis

    def aws_clients(self):
        raise AssertionError("Redis wiring must not go through AWS clients")


def test_async_redis_provider_uses_explicit_core_redis_provider():
    core = _FakeCore()

    assert provide_async_redis_client(core) is core.async_redis


def test_session_memory_store_uses_explicit_core_redis_provider():
    core = _FakeCore()

    store = provide_session_memory_store(
        core,
        {"session_memory": {"ttl_seconds": 120, "max_messages": 5}},
    )

    assert isinstance(store, RedisSessionMemoryStore)
    assert store.r is core.sync_redis
    assert store.ttl == 120
    assert store.max_messages == 5


def test_session_memory_store_inmemory_mode_does_not_touch_redis():
    store = provide_session_memory_store(
        _FakeCore(),
        {"session_memory": {"use_inmemory_store": True, "ttl_seconds": 60, "max_messages": 3}},
    )

    assert isinstance(store, InMemorySessionMemoryStore)


def test_record_context_memory_store_uses_explicit_core_redis_provider():
    core = _FakeCore()

    store = provide_record_context_memory_store(
        core,
        {"record_context_memory": {"enabled": True, "ttl_seconds": 120}},
    )

    assert isinstance(store, RedisRecordContextMemoryStore)
    assert store.redis_client is core.sync_redis


def test_record_context_memory_store_disabled_does_not_touch_redis():
    class _NoRedisCore(_FakeCore):
        def redis_client(self):
            raise AssertionError("Disabled record memory should not request Redis")

    assert provide_record_context_memory_store(
        _NoRedisCore(),
        {"record_context_memory": {"enabled": False}},
    ) is None


def test_record_context_memory_store_inmemory_mode_does_not_touch_redis():
    store = provide_record_context_memory_store(
        _FakeCore(),
        {"record_context_memory": {"enabled": True, "use_inmemory_store": True, "ttl_seconds": 60}},
    )

    assert isinstance(store, InMemoryRecordContextMemoryStore)
