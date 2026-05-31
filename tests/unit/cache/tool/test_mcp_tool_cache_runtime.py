import fnmatch
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from context_engine.cache.tool.mcp_tool_cache import MCPToolCache


class _FakeRedis:
    def __init__(self):
        self.values = {}
        self.hashes = {}
        self.expirations = {}
        self.deleted = []
        self.script_load_calls = 0
        self.evalsha_calls = []
        self.fail_ping = False
        self.fail_ops = False

    async def ping(self):
        if self.fail_ping:
            raise RuntimeError("redis down")
        return True

    async def get(self, key):
        if self.fail_ops:
            raise RuntimeError("get failed")
        return self.values.get(key)

    async def setex(self, key, ttl, value):
        if self.fail_ops:
            raise RuntimeError("set failed")
        self.values[key] = value
        self.expirations[key] = ttl

    async def delete(self, key):
        if self.fail_ops:
            raise RuntimeError("delete failed")
        removed = 0
        if key in self.values:
            removed += 1
            del self.values[key]
        if key in self.hashes:
            removed += 1
            del self.hashes[key]
        self.deleted.append(key)
        return removed

    async def exists(self, key):
        if self.fail_ops:
            raise RuntimeError("exists failed")
        return int(key in self.values or key in self.hashes)

    async def hincrby(self, key, field, amount):
        if self.fail_ops:
            raise RuntimeError("stats failed")
        self.hashes.setdefault(key, {})
        self.hashes[key][field] = str(int(self.hashes[key].get(field, 0)) + amount)

    async def hgetall(self, key):
        if self.fail_ops:
            raise RuntimeError("hgetall failed")
        return dict(self.hashes.get(key, {}))

    async def hdel(self, key, field):
        self.hashes.get(key, {}).pop(field, None)

    async def script_load(self, _script):
        self.script_load_calls += 1
        return f"sha-{self.script_load_calls}"

    async def evalsha(
        self, sha, _key_count, meta_key, _max_entries, entry_id, meta_json
    ):
        self.evalsha_calls.append((sha, meta_key, entry_id, meta_json))
        self.hashes.setdefault(meta_key, {})[entry_id] = meta_json

    async def expire(self, key, ttl):
        self.expirations[key] = ttl

    async def scan_iter(self, match, count=500):
        if self.fail_ops:
            raise RuntimeError("scan failed")
        for key in list(self.values) + list(self.hashes):
            if fnmatch.fnmatch(key, match):
                yield key


class _FakeEvaluator:
    def __init__(self, *, embedding=None, match=None):
        self.embedding = embedding if embedding is not None else [0.1, 0.2]
        self.match = match or SimpleNamespace(matched=True, index=0, score=0.92)
        self.embedded = []
        self.match_calls = []

    def embed(self, text):
        self.embedded.append(text)
        return self.embedding

    def find_best_match(self, query_embedding, embeddings, threshold):
        self.match_calls.append((query_embedding, embeddings, threshold))
        return self.match


@pytest.mark.asyncio
async def test_mcp_tool_cache_exact_path_preserves_result_type_and_safe_metadata():
    redis = _FakeRedis()
    cache = MCPToolCache(redis, default_ttl=42)
    args = {
        "query": "sensitive free text",
        "amount": 100,
        "long_value": "x" * 130,
        "ids": ["doc-1", "doc-2"],
        "options": {"mode": "strict"},
    }
    result = {"answer": 100, "items": [1, 2]}

    assert await cache.set_tool_result(
        "calculator", args, result, business_id="biz-1", user_id="user-1"
    )
    assert (
        await cache.get_tool_result(
            "calculator", args, business_id="biz-1", user_id="user-1"
        )
        == result
    )

    stored_entry = json.loads(next(iter(redis.values.values())))
    assert stored_entry["tool_name"] == "calculator"
    assert stored_entry["tool_args"]["query_hash"]
    assert "sensitive free text" not in json.dumps(stored_entry["tool_args"])
    assert stored_entry["tool_args"]["ids_count"] == 2
    assert stored_entry["tool_args"]["options_keys"] == ["mode"]
    assert redis.hashes[cache.stats_key]["hits"] == "1"


@pytest.mark.asyncio
async def test_mcp_tool_cache_requires_business_and_user_identity():
    redis = _FakeRedis()
    cache = MCPToolCache(redis)

    assert (
        await cache.get_tool_result("tool", {}, business_id="biz-1", user_id=None)
        is None
    )
    assert not await cache.set_tool_result(
        "tool", {}, {}, business_id=None, user_id="user-1"
    )

    assert redis.values == {}
    assert redis.hashes[cache.stats_key]["misses"] == "1"


@pytest.mark.asyncio
async def test_mcp_tool_cache_semantic_path_reads_payload_only_after_confirmed_match():
    redis = _FakeRedis()
    evaluator = _FakeEvaluator()
    cache = MCPToolCache(
        redis,
        semantic_enabled=True,
        similarity_evaluator=evaluator,
        similarity_threshold=0.8,
    )
    args = {"query": "payment clause", "document_id": "doc-1"}
    result = [{"content": "payment due in 30 days"}]

    assert await cache.set_tool_result(
        "document_search", args, result, ttl=55, business_id="biz-1", user_id="user-1"
    )
    cached = await cache.get_tool_result(
        "document_search",
        {"query": "payment terms", "document_id": "doc-1"},
        business_id="biz-1",
        user_id="user-1",
    )

    assert cached == result
    assert evaluator.embedded == ["payment clause", "payment terms"]
    assert redis.script_load_calls == 1
    assert redis.hashes[cache.stats_key]["hits"] == "1"


@pytest.mark.asyncio
async def test_mcp_tool_cache_semantic_path_misses_on_empty_query_or_unhealthy_redis():
    redis = _FakeRedis()
    cache = MCPToolCache(
        redis, semantic_enabled=True, similarity_evaluator=_FakeEvaluator()
    )

    assert (
        await cache.set_tool_result(
            "document_search",
            {"query": ""},
            {},
            business_id="biz-1",
            user_id="user-1",
        )
        is False
    )

    redis.fail_ping = True
    cache._last_health_check = datetime.now(timezone.utc) - timedelta(seconds=61)
    assert (
        await cache.get_tool_result(
            "document_search",
            {"query": "payment"},
            business_id="biz-1",
            user_id="user-1",
        )
        is None
    )


@pytest.mark.asyncio
async def test_mcp_tool_cache_generic_helpers_and_stats_are_best_effort():
    redis = _FakeRedis()
    cache = MCPToolCache(redis, default_ttl=12)

    assert await cache.set("tool_cache:custom", {"value": 1})
    assert await cache.get("tool_cache:custom") == {"value": 1}
    assert await cache.exists("tool_cache:custom")
    stats = await cache.get_stats()
    assert stats["current_size"] >= 1
    assert stats["tool_cache_hits"] == 0
    assert stats["tool_cache_misses"] == 0
    assert await cache.delete("tool_cache:custom")
    assert not await cache.exists("tool_cache:custom")

    await cache.set("tool_cache:one", {"value": 1})
    await cache.set("tool_cache:two", {"value": 2})
    assert await cache.clear()
    assert "tool_cache:one" in redis.deleted
    assert "tool_cache:two" in redis.deleted
    assert cache.stats_key in redis.deleted


@pytest.mark.asyncio
async def test_mcp_tool_cache_generic_helper_failures_do_not_escape():
    redis = _FakeRedis()
    redis.fail_ops = True
    cache = MCPToolCache(redis)

    assert await cache.get("broken") is None
    assert not await cache.set("broken", {"value": 1})
    assert not await cache.delete("broken")
    assert not await cache.exists("broken")
    assert not await cache.clear()
    assert await cache.get_stats() == {}
