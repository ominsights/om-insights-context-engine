import fnmatch

import pytest

from context_engine.cache.core.cache_scope import CacheScope
from context_engine.cache.core.request_execution_signature import RequestExecutionSignature
from context_engine.cache.response.exact_cache import ExactMatchCache


class _FakeRedis:
    def __init__(self, *, fail=False):
        self.values = {}
        self.fail = fail
        self.deleted = []

    async def get(self, key):
        if self.fail:
            raise RuntimeError("redis down")
        return self.values.get(key)

    async def setex(self, key, ttl, value):
        if self.fail:
            raise RuntimeError("redis down")
        self.values[key] = value

    async def scan_iter(self, *, match, count):
        if self.fail:
            raise RuntimeError("redis down")
        for key in list(self.values):
            if fnmatch.fnmatch(key, match):
                yield key

    async def delete(self, key):
        if self.fail:
            raise RuntimeError("redis down")
        self.deleted.append(key)
        self.values.pop(key, None)


def _scope(business="biz-1", user="user-1", session="sess-1", signature="sig-1"):
    return CacheScope(
        business_id=business,
        user_id=user,
        session_id=session,
        response_signature=RequestExecutionSignature.from_components({"sig": signature}),
    )


@pytest.mark.asyncio
async def test_exact_cache_normalizes_duplicate_turns_inside_same_scope():
    redis = _FakeRedis()
    cache = ExactMatchCache(redis, default_ttl=30)
    scope = _scope()

    stored = await cache.set("  What are GST deadlines?? ", scope, {"answer": "April"})
    cached = await cache.get("what   are gst deadlines", scope)

    assert stored is True
    assert cached == {"answer": "April"}


@pytest.mark.asyncio
async def test_exact_cache_invalid_json_or_redis_failure_fails_open():
    redis = _FakeRedis()
    cache = ExactMatchCache(redis)
    redis.values[cache._build_key("hello", _scope())] = "{not-json"

    assert await cache.get("hello", _scope()) is None
    assert await ExactMatchCache(_FakeRedis(fail=True)).get("hello", _scope()) is None
    assert await ExactMatchCache(_FakeRedis(fail=True)).set("hello", _scope(), {"answer": "x"}) is False
    assert await ExactMatchCache(_FakeRedis(fail=True)).clear() is False


@pytest.mark.asyncio
async def test_exact_cache_invalidates_business_and_session_without_cross_scope_deletes():
    redis = _FakeRedis()
    cache = ExactMatchCache(redis)
    await cache.set("same", _scope(business="biz-1", user="u1", session="s1"), {"answer": "1"})
    await cache.set("same", _scope(business="biz-1", user="u2", session="s2"), {"answer": "2"})
    await cache.set("same", _scope(business="biz-2", user="u1", session="s1"), {"answer": "3"})

    deleted_business = await cache.invalidate_business("biz-1")

    assert deleted_business == 2
    assert len(redis.values) == 1
    assert next(iter(redis.values)).find("biz-2") >= 0

    await cache.set("same", _scope(business="biz-1", user="u1", session="target"), {"answer": "4"})
    await cache.set("same", _scope(business="biz-2", user="u9", session="target"), {"answer": "5"})
    await cache.set("same", _scope(business="biz-2", user="u9", session="other"), {"answer": "6"})

    deleted_session = await cache.invalidate_session("target")

    assert deleted_session == 2
    assert all(":target:" not in key for key in redis.values)
    assert await cache.invalidate_session("") == 0
