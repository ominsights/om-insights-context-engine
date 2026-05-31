import json

from context_engine.memory.record_context.models import RecordContextMemoryEntry
from context_engine.memory.record_context.redis_store import RedisRecordContextMemoryStore


class _Pipeline:
    def __init__(self, redis):
        self.redis = redis
        self.ops = []

    def hset(self, key, mapping):
        self.ops.append(("hset", key, mapping))
        return self

    def expire(self, key, ttl):
        self.ops.append(("expire", key, ttl))
        return self

    def execute(self):
        for op in self.ops:
            if op[0] == "hset":
                _, key, mapping = op
                self.redis.hashes.setdefault(key, {}).update(mapping)
            elif op[0] == "expire":
                _, key, ttl = op
                self.redis.ttls[key] = ttl


class _FakeRedis:
    def __init__(self, *, fail=False):
        self.fail = fail
        self.hashes = {}
        self.ttls = {}
        self.deleted = []

    def pipeline(self):
        if self.fail:
            raise RuntimeError("redis down")
        return _Pipeline(self)

    def hgetall(self, key):
        if self.fail:
            raise RuntimeError("redis down")
        return self.hashes.get(key, {})

    def delete(self, key):
        if self.fail:
            raise RuntimeError("redis down")
        self.deleted.append(key)
        self.hashes.pop(key, None)


def _entry(user_id="user-1"):
    return RecordContextMemoryEntry.create(
        business_id="biz-1",
        user_id=user_id,
        session_id="sess-1",
        record_scope={"domain": "legal", "kind": "matter", "id": "matter-1"},
        record_context_hash="hash-1",
        record_context_version="v1",
        record_context={"source_blocks": [{"label": "Matter", "content": "Facts"}]},
    )


def test_redis_record_context_store_round_trips_and_uses_user_isolated_key():
    redis = _FakeRedis()
    store = RedisRecordContextMemoryStore(redis, ttl_seconds=30, key_prefix="ce")
    entry = _entry()

    store.save(entry)
    loaded = store.load(business_id="biz-1", session_id="sess-1", user_id="user-1")

    assert loaded == entry
    assert list(redis.hashes) == ["ce:recordctx:{biz-1:user-1:sess-1}"]
    assert redis.ttls["ce:recordctx:{biz-1:user-1:sess-1}"] == 30


def test_redis_record_context_store_handles_bytes_and_corrupt_payload_via_fallback():
    redis = _FakeRedis()
    store = RedisRecordContextMemoryStore(redis, ttl_seconds=30)
    entry = _entry()
    store.save(entry)
    key = "ctxeng:recordctx:{biz-1:user-1:sess-1}"
    redis.hashes[key] = {b"entry": json.dumps(entry.to_dict()).encode("utf-8")}

    assert store.load(business_id="biz-1", session_id="sess-1", user_id="user-1") == entry

    redis.hashes[key] = {"entry": "{not-json"}
    assert store.load(business_id="biz-1", session_id="sess-1", user_id="user-1") == entry


def test_redis_record_context_store_falls_back_when_redis_is_unavailable_and_clear_is_terminal():
    store = RedisRecordContextMemoryStore(_FakeRedis(fail=True), ttl_seconds=30)
    entry = _entry()

    store.save(entry)
    assert store.load(business_id="biz-1", session_id="sess-1", user_id="user-1") == entry

    store.clear(business_id="biz-1", session_id="sess-1", user_id="user-1")

    assert store.load(business_id="biz-1", session_id="sess-1", user_id="user-1") is None
