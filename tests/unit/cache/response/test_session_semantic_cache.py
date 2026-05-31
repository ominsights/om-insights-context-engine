import fnmatch
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from context_engine.cache.core.cache_scope import CacheScope
from context_engine.cache.response.session_semantic_cache import SessionSemanticCache
from context_engine.models.request import Request


def _request(**overrides):
    data = {
        "request_id": "req-1",
        "business_id": "biz-1",
        "user_id": "user-1",
        "session_id": "session-1",
        "query": "Find payment terms in the selected agreement",
    }
    data.update(overrides)
    return Request(**data)


def _scope(request=None):
    return CacheScope.from_request(request or _request())


class _FakeRedis:
    def __init__(self):
        self.values = {}
        self.hashes = {}
        self.expirations = {}
        self.ping_calls = 0
        self.script_load_calls = 0
        self.evalsha_calls = []
        self.fail_ping = False
        self.fail_evalsha_once = False
        self.fail_scan = False

    async def ping(self):
        self.ping_calls += 1
        if self.fail_ping:
            raise RuntimeError("redis down")
        return True

    async def hgetall(self, key):
        return dict(self.hashes.get(key, {}))

    async def mget(self, keys):
        return [self.values.get(key) for key in keys]

    async def setex(self, key, ttl, value):
        self.values[key] = value
        self.expirations[key] = ttl

    async def script_load(self, _script):
        self.script_load_calls += 1
        return f"sha-{self.script_load_calls}"

    async def evalsha(
        self, sha, _key_count, meta_key, _max_entries, entry_id, meta_json
    ):
        self.evalsha_calls.append((sha, meta_key, entry_id, meta_json))
        if self.fail_evalsha_once:
            self.fail_evalsha_once = False
            raise RuntimeError("NOSCRIPT No matching script")
        self.hashes.setdefault(meta_key, {})[entry_id] = meta_json

    async def expire(self, key, ttl):
        self.expirations[key] = ttl

    async def delete(self, key):
        removed = 0
        if key in self.values:
            removed += 1
            del self.values[key]
        if key in self.hashes:
            removed += 1
            del self.hashes[key]
        return removed

    async def scan_iter(self, match, count=100):
        if self.fail_scan:
            raise RuntimeError("scan failed")
        for key in list(self.hashes) + list(self.values):
            if fnmatch.fnmatch(key, match):
                yield key


class _FakeEvaluator:
    def __init__(self, *, embedding=None, matches=None):
        self.embedding = embedding if embedding is not None else [0.1, 0.2]
        self.matches = matches or []
        self.embedded_texts = []
        self.match_calls = []

    def embed(self, text):
        self.embedded_texts.append(text)
        return self.embedding

    def find_all_matches(self, query_embedding, embeddings, threshold):
        self.match_calls.append((query_embedding, embeddings, threshold))
        return self.matches


def _match(index, score):
    return SimpleNamespace(index=index, score=score)


@pytest.mark.asyncio
async def test_session_semantic_cache_health_check_is_cached_and_can_mark_unhealthy():
    redis = _FakeRedis()
    cache = SessionSemanticCache(redis, _FakeEvaluator())

    assert await cache._check_redis_health() is True
    redis.fail_ping = True
    assert await cache._check_redis_health() is True
    cache._last_health_check = datetime.now(timezone.utc) - timedelta(seconds=61)

    assert await cache._check_redis_health() is False
    assert cache.is_available is False


def test_session_semantic_cache_context_string_uses_only_recent_user_messages():
    cache = SessionSemanticCache(_FakeRedis(), _FakeEvaluator())
    request = _request(
        metadata={
            "recent_user_messages": [
                "oldest",
                "middle",
                "latest",
            ]
        }
    )

    assert (
        cache._build_context_string(request)
        == "Find payment terms in the selected agreement | middle | latest"
    )


@pytest.mark.asyncio
async def test_session_semantic_cache_get_returns_none_for_cold_or_unusable_meta():
    redis = _FakeRedis()
    cache = SessionSemanticCache(redis, _FakeEvaluator())
    request = _request()
    scope = _scope(request)

    assert await cache.get(request, scope) is None

    meta_key = cache._build_meta_key(scope)
    redis.hashes[meta_key] = {
        "bad-json": "{bad",
        "missing-embedding": json.dumps({"payload_key": "payload-1"}),
    }

    assert await cache.get(request, scope) is None


@pytest.mark.asyncio
async def test_session_semantic_cache_get_merges_safe_matches_and_deduplicates_tool_results():
    redis = _FakeRedis()
    evaluator = _FakeEvaluator(matches=[_match(0, 0.94), _match(1, 0.88)])
    cache = SessionSemanticCache(redis, evaluator)
    request = _request()
    scope = _scope(request)
    meta_key = cache._build_meta_key(scope)
    redis.hashes[meta_key] = {
        "first": json.dumps(
            {
                "context_embedding": [0.1],
                "payload_key": "payload:first",
                "query_text": request.query,
            }
        ),
        "second": json.dumps(
            {
                "context_embedding": [0.2],
                "payload_key": "payload:second",
                "query_text": request.query,
            }
        ),
    }
    redis.values["payload:first"] = json.dumps(
        {
            "response": "First answer",
            "response_mode": "summary",
            "context_strategy": {"recipe_name": "conversational_query"},
            "tool_results": [
                "legacy chunk",
                {"chunk_id": "chunk-1", "content": "A", "citation_score": 2},
            ],
        }
    )
    redis.values["payload:second"] = json.dumps(
        {
            "response": "Second answer",
            "response_mode": "detailed",
            "context_strategy": {"recipe_name": "ignored_after_first"},
            "tool_results": [
                {"chunk_id": "chunk-1", "content": "A", "citation_score": 3},
                {"content": "B", "citation_score": 1},
            ],
        }
    )

    payload = await cache.get(request, scope)

    assert payload["response_mode"] == "summary"
    assert payload["context_strategy"] == {"recipe_name": "conversational_query"}
    assert "[Score: 0.94 | Turn Context]\nFirst answer" in payload["response"]
    assert "[Score: 0.88 | Turn Context]\nSecond answer" in payload["response"]
    assert payload["tool_results"] == [
        {"chunk_id": "chunk-1", "content": "A", "citation_score": 5},
        {"content": "B", "citation_score": 1},
        {"content": "legacy chunk", "citation_score": 0},
    ]
    assert evaluator.embedded_texts == [request.query]


@pytest.mark.asyncio
async def test_session_semantic_cache_get_rejects_matches_without_payloads_or_responses():
    redis = _FakeRedis()
    evaluator = _FakeEvaluator(matches=[_match(0, 0.91), _match(1, 0.9)])
    cache = SessionSemanticCache(redis, evaluator)
    request = _request()
    scope = _scope(request)
    meta_key = cache._build_meta_key(scope)
    redis.hashes[meta_key] = {
        "no-payload": json.dumps(
            {"context_embedding": [0.1], "query_text": request.query}
        ),
        "empty-response": json.dumps(
            {
                "context_embedding": [0.2],
                "payload_key": "payload:empty",
                "query_text": request.query,
            }
        ),
    }
    redis.values["payload:empty"] = json.dumps({"response": "", "tool_results": []})

    assert await cache.get(request, scope) is None


@pytest.mark.asyncio
async def test_session_semantic_cache_set_payload_writes_payload_and_recovers_from_noscript():
    redis = _FakeRedis()
    redis.fail_evalsha_once = True
    cache = SessionSemanticCache(
        redis, _FakeEvaluator(embedding=[0.4, 0.5]), ttl_seconds=77
    )
    request = _request(query="Find invoice number 12345")
    scope = _scope(request)

    written = await cache.set_payload(
        request,
        scope,
        {"response": "cached answer", "tool_results": [{"content": "evidence"}]},
    )

    assert written is True
    assert redis.script_load_calls == 2
    assert len(redis.values) == 1
    payload_key, payload_json = next(iter(redis.values.items()))
    assert payload_key.startswith("cache:session:payload:s_")
    assert json.loads(payload_json)["response"] == "cached answer"
    meta_key = cache._build_meta_key(scope)
    meta = json.loads(next(iter(redis.hashes[meta_key].values())))
    assert meta["context_embedding"] == [0.4, 0.5]
    assert meta["payload_key"] == payload_key
    assert meta["request_signature"] == scope.response_signature.signature_hash
    assert "query_constraints" in meta
    assert redis.expirations[meta_key] == 77


@pytest.mark.asyncio
async def test_session_semantic_cache_set_payload_skips_when_embedding_or_redis_unavailable():
    redis = _FakeRedis()
    redis.fail_ping = True
    cache = SessionSemanticCache(redis, _FakeEvaluator())
    cache._last_health_check = datetime.now(timezone.utc) - timedelta(seconds=61)

    assert await cache.set_payload(_request(), _scope(), {"response": "x"}) is False

    redis = _FakeRedis()
    cache = SessionSemanticCache(redis, _FakeEvaluator(embedding=[]))
    assert await cache.set_payload(_request(), _scope(), {"response": "x"}) is False


@pytest.mark.asyncio
async def test_session_semantic_cache_invalidation_deletes_meta_and_payload_keys():
    redis = _FakeRedis()
    cache = SessionSemanticCache(redis, _FakeEvaluator())
    scope = _scope()
    meta_key = cache._build_meta_key(scope)
    redis.hashes[meta_key] = {
        "valid": json.dumps({"payload_key": "payload:one"}),
        "malformed": "{bad",
    }
    redis.values["payload:one"] = json.dumps({"response": "cached"})

    assert await cache.invalidate_session("session-1") == 1

    assert meta_key not in redis.hashes
    assert "payload:one" not in redis.values
    assert await cache.invalidate_session("") == 0


@pytest.mark.asyncio
async def test_session_semantic_cache_invalidation_failures_return_zero():
    redis = _FakeRedis()
    redis.fail_scan = True
    cache = SessionSemanticCache(redis, _FakeEvaluator())

    assert await cache.invalidate_business("biz-1") == 0
