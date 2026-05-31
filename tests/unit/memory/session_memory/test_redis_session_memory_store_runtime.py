from context_engine.memory.session_memory import redis_session_memory_store as redis_store_module
from context_engine.memory.session_memory.redis_session_memory_store import RedisSessionMemoryStore
from context_engine.models.session import ChatMessage, SessionContext


class _Pipeline:
    def __init__(self, redis):
        self.redis = redis
        self.ops = []

    def lrange(self, key, start, end):
        self.ops.append(("lrange", key, start, end))
        return self

    def hgetall(self, key):
        self.ops.append(("hgetall", key))
        return self

    def hset(self, key, mapping):
        self.ops.append(("hset", key, mapping))
        return self

    def expire(self, key, ttl):
        self.ops.append(("expire", key, ttl))
        return self

    def delete(self, key):
        self.ops.append(("delete", key))
        return self

    def rpush(self, key, *values):
        self.ops.append(("rpush", key, values))
        return self

    def ltrim(self, key, start, end):
        self.ops.append(("ltrim", key, start, end))
        return self

    def execute(self):
        results = []
        for op in self.ops:
            name = op[0]
            if name == "lrange":
                _, key, start, end = op
                values = self.redis.lists.get(key, [])
                results.append(values[start if start >= 0 else max(len(values) + start, 0):None if end == -1 else end + 1])
            elif name == "hgetall":
                _, key = op
                results.append(self.redis.hashes.get(key, {}))
            elif name == "hset":
                _, key, mapping = op
                self.redis.hashes.setdefault(key, {}).update(mapping)
            elif name == "expire":
                _, key, ttl = op
                self.redis.ttls[key] = ttl
            elif name == "delete":
                _, key = op
                self.redis.lists.pop(key, None)
                self.redis.hashes.pop(key, None)
            elif name == "rpush":
                _, key, values = op
                self.redis.lists.setdefault(key, []).extend(values)
            elif name == "ltrim":
                _, key, start, end = op
                values = self.redis.lists.get(key, [])
                self.redis.lists[key] = values[start if start >= 0 else max(len(values) + start, 0):None if end == -1 else end + 1]
        return results


class _FakeRedis:
    def __init__(self):
        self.lists = {}
        self.hashes = {}
        self.sets = {}
        self.ttls = {}
        self.deleted = []
        self.removed = []
        self.ping_calls = 0

    def ping(self):
        self.ping_calls += 1

    def pipeline(self):
        return _Pipeline(self)

    def hgetall(self, key):
        return self.hashes.get(key, {})

    def sadd(self, key, value):
        self.sets.setdefault(key, set()).add(value)

    def expire(self, key, ttl):
        self.ttls[key] = ttl

    def smembers(self, key):
        return self.sets.get(key, set())

    def delete(self, key):
        self.deleted.append(key)
        self.lists.pop(key, None)
        self.hashes.pop(key, None)

    def srem(self, key, value):
        self.removed.append((key, value))
        self.sets.setdefault(key, set()).discard(value)


class _FailingRedis(_FakeRedis):
    def ping(self):
        raise RuntimeError("redis down")


class _FakeBatch:
    def __init__(self, is_atomic):
        self.is_atomic = is_atomic
        self.ops = []

    def delete(self, key):
        self.ops.append(("delete", key))

    def rpush(self, key, values):
        self.ops.append(("rpush", key, list(values)))

    def hset(self, key, mapping):
        self.ops.append(("hset", key, mapping))

    def expire(self, key, ttl):
        self.ops.append(("expire", key, ttl))


class _AtomicRedis(_FakeRedis):
    def __init__(self, *, fail_exec=False):
        super().__init__()
        self.fail_exec = fail_exec
        self.batches = []

    def exec(self, batch, raise_on_error):
        self.batches.append((batch, raise_on_error))
        if self.fail_exec:
            raise RuntimeError("atomic unsupported")
        for op in batch.ops:
            name = op[0]
            if name == "delete":
                self.lists.pop(op[1], None)
            elif name == "rpush":
                self.lists.setdefault(op[1], []).extend(op[2])
            elif name == "hset":
                self.hashes.setdefault(op[1], {}).update(op[2])
            elif name == "expire":
                self.ttls[op[1]] = op[2]


def _context():
    return SessionContext(
        business_id="biz-1",
        user_id="user-1",
        session_id="sess-1",
        history=[
            ChatMessage(role="human", content="hello"),
            ChatMessage(role="ai", content="answer", meta={"tool": "document_search"}),
        ],
        meta={
            "total_turns": "2",
            "scope_ledger": [{"scope_type": "document"}],
            "last_access_ts": 1,
            "created_ts": 1,
        },
    )


def test_redis_session_memory_store_round_trips_and_keeps_user_session_index():
    redis = _FakeRedis()
    store = RedisSessionMemoryStore(redis, ttl_seconds=30, max_messages=10, key_prefix="ce")

    store.save_context(_context())
    loaded = store.load_context("biz-1", "sess-1", "user-1")

    assert loaded is not None
    assert [message.content for message in loaded.history] == ["hello", "answer"]
    assert loaded.history[1].meta == {"tool": "document_search"}
    assert loaded.meta["scope_ledger"] == [{"scope_type": "document"}]
    assert loaded.meta["last_access_ts"] != 1
    assert loaded.meta["created_ts"] != 1
    assert store.list_user_sessions("biz-1", "user-1") == ["sess-1"]
    assert "ce:sess:{biz-1:user-1:sess-1}:history" in redis.ttls
    assert "ce:sess:{biz-1:user-1:sess-1}:meta" in redis.ttls


def test_redis_session_memory_store_uses_fallback_when_health_check_fails():
    store = RedisSessionMemoryStore(_FailingRedis(), ttl_seconds=30, max_messages=10)
    store._last_health_check = 0
    context = _context()

    store.save_context(context)
    loaded = store.load_context("biz-1", "sess-1", "user-1")

    assert loaded is not None
    assert loaded.history[0].content == "hello"
    assert loaded.meta["total_turns"] == "2"


def test_redis_session_memory_update_meta_preserves_newer_turn_and_summary():
    redis = _FakeRedis()
    store = RedisSessionMemoryStore(redis, ttl_seconds=30, max_messages=10)
    store.update_meta(
        "biz-1",
        "sess-1",
        {"total_turns": "5", "turn_count": "5", "rolling_summary": "new", "rolling_summary_turn": "5"},
        "user-1",
    )

    store.update_meta(
        "biz-1",
        "sess-1",
        {"total_turns": "3", "turn_count": "3", "rolling_summary": "old", "rolling_summary_turn": "2"},
        "user-1",
    )

    meta_key = "ctxeng:sess:{biz-1:user-1:sess-1}:meta"
    assert redis.hashes[meta_key]["total_turns"] == "5"
    assert redis.hashes[meta_key]["turn_count"] == "5"
    assert redis.hashes[meta_key]["rolling_summary"] == "new"
    assert redis.hashes[meta_key]["rolling_summary_turn"] == "5"


def test_redis_session_memory_clear_removes_session_and_user_index():
    redis = _FakeRedis()
    store = RedisSessionMemoryStore(redis, ttl_seconds=30, max_messages=10)
    store.save_context(_context())

    store.clear_context("biz-1", "sess-1", "user-1")

    assert redis.deleted == [
        "ctxeng:sess:{biz-1:user-1:sess-1}:history",
        "ctxeng:sess:{biz-1:user-1:sess-1}:meta",
    ]
    assert redis.removed == [("ctxeng:user_sessions:biz-1:user-1", "sess-1")]


def test_redis_session_memory_atomic_save_uses_cluster_batch(monkeypatch):
    monkeypatch.setattr(redis_store_module, "ClusterBatch", _FakeBatch)
    redis = _AtomicRedis()
    store = RedisSessionMemoryStore(redis, ttl_seconds=30, max_messages=10)

    store.save_context(_context())

    assert len(redis.batches) == 1
    batch, raise_on_error = redis.batches[0]
    assert batch.is_atomic is True
    assert raise_on_error is False
    assert "ctxeng:sess:{biz-1:user-1:sess-1}:history" in redis.lists


def test_redis_session_memory_atomic_save_falls_back_to_pipeline(monkeypatch):
    monkeypatch.setattr(redis_store_module, "ClusterBatch", _FakeBatch)
    redis = _AtomicRedis(fail_exec=True)
    store = RedisSessionMemoryStore(redis, ttl_seconds=30, max_messages=10)

    store.save_context(_context())

    assert len(redis.batches) == 1
    assert "ctxeng:sess:{biz-1:user-1:sess-1}:history" in redis.lists
