import asyncio
from types import SimpleNamespace
from datetime import datetime, timedelta, timezone

import pytest

from context_engine.cache.core.cache_scope import CacheScope
from context_engine.cache.interceptor import CacheInterceptor
from context_engine.cache.response.exact_cache import ExactMatchCache
from context_engine.cache.response.session_semantic_cache import SessionSemanticCache
from context_engine.cache.response.tiered_cache import TieredResponseCache
from context_engine.cache.response.tool_result_projection import cache_safe_tool_results
from context_engine.cache.response.write_back import schedule_response_cache_write
from context_engine.cache.exact_cache_hit_hooks import (
    build_exact_cache_hit_hook_payload,
    run_exact_cache_hit_hooks,
)
from context_engine.cache.tool.mcp_tool_cache import MCPToolCache
from context_engine.models.context_strategy import ContextStrategyTrace
from context_engine.grounding.models import (
    GroundingAction,
    GroundingGuardResult,
    GroundingMode,
)
from context_engine.models.mcp_response import CEResponseData, InternalResponseBundle
from context_engine.models.phase_results import LLMResult, PreLLMResult
from context_engine.models.request import Request
from context_engine.pipeline.executors.post_llm.default_post_llm_executor import (
    DefaultPostLLMExecutor,
)


def _request(**overrides):
    data = {
        "request_id": "req-1",
        "business_id": "biz-1",
        "user_id": "user-1",
        "session_id": "sess-1",
        "query": "Find the payment clause",
    }
    data.update(overrides)
    return Request(**data)


def test_cache_scope_changes_with_filters_and_model_policy():
    base = CacheScope.from_request(_request(filters={"project_id": "project-a"}))
    other_project = CacheScope.from_request(
        _request(filters={"project_id": "project-b"})
    )
    strong = CacheScope.from_request(
        _request(
            filters={"project_id": "project-a"},
            metadata={"execution_policy": {"llm_tier": "strong"}},
        )
    )
    other_user = CacheScope.from_request(
        _request(filters={"project_id": "project-a"}, user_id="user-2")
    )

    assert base.scope_key != other_project.scope_key
    assert base.scope_key != strong.scope_key
    assert base.scope_key != other_user.scope_key


def test_cache_scope_requires_user_and_session_identity():
    with pytest.raises(ValueError, match="business_id"):
        CacheScope.from_request(_request(business_id=" "))
    with pytest.raises(ValueError, match="user_id"):
        CacheScope.from_request(_request(user_id=None))
    with pytest.raises(ValueError, match="session_id"):
        CacheScope.from_request(_request(session_id=None))


def test_tool_semantic_cache_scope_includes_project_id():
    cache = object.__new__(MCPToolCache)
    cache.cache_prefix = "tool_cache"

    project_a = cache._build_meta_key(
        "document_search",
        {
            "query": "payment clause",
            "document_id": "doc-1",
            "project_id": "project-a",
        },
        "biz-1",
        user_id="user-1",
    )
    project_b = cache._build_meta_key(
        "document_search",
        {
            "query": "payment clause",
            "document_id": "doc-1",
            "project_id": "project-b",
        },
        "biz-1",
        user_id="user-1",
    )

    assert project_a != project_b


def test_tool_semantic_cache_scope_includes_user_id():
    cache = object.__new__(MCPToolCache)
    cache.cache_prefix = "tool_cache"

    user_a = cache._build_meta_key(
        "document_search",
        {
            "query": "payment clause",
            "document_id": "doc-1",
        },
        "biz-1",
        user_id="user-1",
    )
    user_b = cache._build_meta_key(
        "document_search",
        {
            "query": "payment clause",
            "document_id": "doc-1",
        },
        "biz-1",
        user_id="user-2",
    )

    assert user_a != user_b
    assert "user-1" not in user_a


def test_tool_cache_key_builder_requires_concrete_user_scope():
    cache = object.__new__(MCPToolCache)
    cache.cache_prefix = "tool_cache"

    with pytest.raises(ValueError, match="user_id"):
        cache._build_meta_key(
            "document_search",
            {"query": "payment clause"},
            "biz-1",
            user_id=" ",
        )


def test_session_semantic_cache_meta_key_includes_response_signature():
    cache = object.__new__(SessionSemanticCache)
    cache.cache_prefix = "cache:session"
    project_a = CacheScope.from_request(_request(filters={"project_id": "project-a"}))
    project_b = CacheScope.from_request(_request(filters={"project_id": "project-b"}))

    project_a_key = cache._build_meta_key(project_a)
    project_b_key = cache._build_meta_key(project_b)

    assert project_a_key != project_b_key
    assert project_a.response_signature.key_suffix in project_a_key


def test_cache_safe_tool_result_projection_is_idempotent():
    raw = [
        {
            "content": "Payment clause evidence content due within thirty days.",
            "tool_name": "document_search",
            "sources": [{"document_id": "doc-1", "filename": "contract.pdf"}],
        }
    ]

    compact = cache_safe_tool_results(
        raw,
        "The payment clause evidence content is due within thirty days.",
    )
    compact_again = cache_safe_tool_results(compact, "different answer text")

    assert compact
    assert compact_again == compact
    assert compact_again[0]["tool_name"] == "document_search"
    assert compact_again[0]["sources"][0]["source_id"] == "doc-1"
    assert compact_again[0]["sources"][0]["label"] == "contract.pdf"
    assert compact_again[0]["cited"] is True
    assert compact_again[0]["citation_score"] == 1


class _Hook:
    def __init__(self):
        self.events = []

    async def handle(self, *, event_name, payload):
        self.events.append((event_name, payload))


class _Persistence:
    def __init__(self):
        self.calls = 0

    async def persist_turn_async(self, **_kwargs):
        self.calls += 1
        return {}


class _Tracker:
    def __init__(self):
        self.context = SimpleNamespace(trace_id="trace-1", stage_metadata={})
        self.stages = []

    def start_stage(self, stage):
        self.stages.append(("start", stage))

    def end_stage(self, stage, status="complete", metadata=None):
        self.stages.append(("end", stage, status, metadata or {}))


class _FakeResponseCache:
    def __init__(self):
        self.session_ids = []
        self.business_ids = []

    async def invalidate_session(self, session_id):
        self.session_ids.append(session_id)
        return {"exact": 1, "semantic": 1}

    async def invalidate_business(self, business_id):
        self.business_ids.append(business_id)
        return {"exact": 99, "semantic": 99}


class _DownRedis:
    async def ping(self):
        raise RuntimeError("redis down")

    async def hincrby(self, *_args, **_kwargs):
        return 0


class _ScanRedis:
    def __init__(self, keys):
        self.keys = keys
        self.deleted = []
        self.last_pattern = None

    async def scan_iter(self, *, match, count):
        self.last_pattern = match
        for key in self.keys:
            yield key

    async def delete(self, key):
        self.deleted.append(key)
        return 1


class _CaptureResponseCache:
    def __init__(self):
        self.calls = []
        self.event = None

    async def set(self, **kwargs):
        self.calls.append(kwargs)
        if self.event:
            self.event.set()


class _FailingReadResponseCache:
    def __init__(self):
        self.set_calls = []

    async def get(self, *_args, **_kwargs):
        raise RuntimeError("redis unavailable")

    async def set(self, **kwargs):
        self.set_calls.append(kwargs)

    async def invalidate_session(self, _session_id):
        return {"exact": 0, "semantic": 0}

    async def invalidate_business(self, _business_id):
        return {"exact": 0, "semantic": 0}

    async def get_stats(self):
        return {"enabled": True}


class _SemanticHitResponseCache:
    def __init__(self, payload=None):
        self.payload = payload or {
            "cache_tier": "semantic",
            "response": "Cached earlier answer",
            "response_mode": "auto",
            "tool_results": [],
            "context_strategy": ContextStrategyTrace().to_response_dict(),
        }
        self.set_calls = []
        self.get_calls = []

    async def get(self, *_args, **_kwargs):
        self.get_calls.append((_args, _kwargs))
        return self.payload

    async def set(self, **kwargs):
        self.set_calls.append(kwargs)

    async def invalidate_session(self, _session_id):
        return {"exact": 0, "semantic": 0}

    async def invalidate_business(self, _business_id):
        return {"exact": 0, "semantic": 0}

    async def get_stats(self):
        return {"enabled": True}


class _Service:
    def __init__(self, response="Fresh answer after cache read failure", recipe_name=None):
        self.calls = []
        self.response = response
        self.recipe = SimpleNamespace(name=recipe_name) if recipe_name else None

    async def process_request(self, request, trace_id=None):
        self.calls.append((request, trace_id))
        return InternalResponseBundle(
            public=CEResponseData(
                request_id=request.request_id,
                trace_id=trace_id or "trace-1",
                response=self.response,
                response_mode="auto",
                context_strategy=ContextStrategyTrace().to_response_dict(),
            ),
            tool_messages=[],
        )


class _MissExact:
    async def get(self, *_args, **_kwargs):
        return None

    async def set(self, *_args, **_kwargs):
        return True

    async def invalidate_business(self, _business_id):
        return 0

    async def invalidate_session(self, _session_id):
        return 0

    async def clear(self):
        return True


class _RecordingSemantic:
    is_available = True

    def __init__(self):
        self.get_calls = []
        self.set_calls = []

    async def get(self, request, scope):
        self.get_calls.append((request, scope))
        return {"response": "semantic", "cache_tier": "semantic"}

    async def set_payload(self, request, scope, payload):
        self.set_calls.append((request, scope, payload))
        return True

    async def invalidate_business(self, _business_id):
        return 0

    async def invalidate_session(self, _session_id):
        return 0


class _Stats:
    async def record_hit(self, *_args, **_kwargs):
        return None

    async def record_miss(self, *_args, **_kwargs):
        return None

    async def get_global_stats(self):
        return {}

    async def reset(self):
        return None


@pytest.mark.asyncio
async def test_cache_interceptor_invalidates_session_without_business_widening():
    cache = _FakeResponseCache()
    interceptor = CacheInterceptor(service=object(), tiered_cache=cache, enabled=True)

    success = await interceptor.invalidate_session("sess-1")

    assert success is True
    assert cache.session_ids == ["sess-1"]
    assert cache.business_ids == []


@pytest.mark.asyncio
async def test_session_semantic_cache_requires_policy_opt_in_even_when_enabled():
    semantic = _RecordingSemantic()
    cache = TieredResponseCache(
        exact_cache=_MissExact(),
        semantic_cache=semantic,
        stats=_Stats(),
        enabled=True,
        tier2_enabled=True,
        tier2_requires_policy_opt_in=True,
    )
    request = _request()
    scope = CacheScope.from_request(request)

    result = await cache.get(request, scope)

    assert result is None
    assert semantic.get_calls == []


@pytest.mark.asyncio
async def test_session_semantic_cache_runs_when_policy_opts_in():
    semantic = _RecordingSemantic()
    cache = TieredResponseCache(
        exact_cache=_MissExact(),
        semantic_cache=semantic,
        stats=_Stats(),
        enabled=True,
        tier2_enabled=True,
        tier2_requires_policy_opt_in=True,
    )
    request = _request(
        metadata={"execution_policy": {"allow_semantic_response_cache": True}}
    )
    scope = CacheScope.from_request(request)

    result = await cache.get(request, scope)

    assert result["cache_tier"] == "semantic"
    assert len(semantic.get_calls) == 1


@pytest.mark.asyncio
async def test_response_cache_payload_does_not_store_separate_grounding_blob():
    semantic = _RecordingSemantic()
    cache = TieredResponseCache(
        exact_cache=_MissExact(),
        semantic_cache=semantic,
        stats=_Stats(),
        enabled=True,
        tier2_enabled=True,
        tier2_requires_policy_opt_in=True,
    )
    request = _request(
        metadata={"execution_policy": {"allow_semantic_response_cache": True}}
    )
    scope = CacheScope.from_request(request)

    await cache.set(
        request=request,
        scope=scope,
        response="Cached answer",
        response_mode="auto",
        tool_results=[],
        context_strategy=ContextStrategyTrace().to_response_dict(),
    )

    assert semantic.set_calls
    payload = semantic.set_calls[0][2]
    assert "grounding_guard_result" not in payload


@pytest.mark.asyncio
async def test_exact_response_cache_invalidates_only_session_pattern():
    redis = _ScanRedis(
        [
            "cache:dedup:biz-1:user-1:sess-1:sig_a:hash",
            "cache:dedup:biz-1:user-2:sess-1:sig_b:hash",
        ]
    )
    cache = ExactMatchCache(redis_client=redis)

    deleted = await cache.invalidate_session("sess-1")

    assert deleted == 2
    assert redis.last_pattern == "cache:dedup:*:*:sess-1:*"
    assert redis.deleted == redis.keys


@pytest.mark.asyncio
async def test_tool_cache_redis_down_is_miss_not_process_local_fallback():
    cache = MCPToolCache(redis_client=_DownRedis(), default_ttl=10)
    cache._last_health_check = datetime.now(timezone.utc) - timedelta(seconds=61)

    result = await cache.get_tool_result(
        "template_tool", {"query": "hello"}, business_id="biz-1"
    )
    written = await cache.set_tool_result(
        "template_tool", {"query": "hello"}, {"ok": True}, business_id="biz-1"
    )

    assert result is None
    assert written is False
    assert not hasattr(cache, "_fallback_cache")


def test_tool_cache_semantic_tool_set_is_config_driven():
    cache = MCPToolCache(
        redis_client=object(),
        similarity_evaluator=object(),
        semantic_enabled=True,
        semantic_tools=["custom_search"],
    )

    assert cache._is_semantic_tool("custom_search") is True
    assert cache._is_semantic_tool("document_search") is False


@pytest.mark.asyncio
async def test_tool_cache_skips_read_and_write_without_user_identity():
    cache = object.__new__(MCPToolCache)
    calls = {"miss": 0, "get": 0, "set": 0}

    async def _record_miss():
        calls["miss"] += 1

    async def _get_exact(*_args, **_kwargs):
        calls["get"] += 1
        return {"unsafe": True}

    async def _set_exact(*_args, **_kwargs):
        calls["set"] += 1
        return True

    cache._record_miss = _record_miss
    cache._get_exact = _get_exact
    cache._set_exact = _set_exact
    cache._is_semantic_tool = lambda _tool_name: False
    cache._get_ttl_for_tool = lambda _tool_name: 300

    result = await cache.get_tool_result(
        "template_tool",
        {"query": "hello"},
        business_id="biz-1",
        user_id=None,
    )
    written = await cache.set_tool_result(
        "template_tool",
        {"query": "hello"},
        {"ok": True},
        business_id="biz-1",
        user_id=None,
    )

    assert result is None
    assert written is False
    assert calls == {"miss": 1, "get": 0, "set": 0}


@pytest.mark.asyncio
async def test_tool_cache_treats_blank_identity_as_missing():
    cache = object.__new__(MCPToolCache)
    calls = {"miss": 0, "get": 0}

    async def _record_miss():
        calls["miss"] += 1

    async def _get_exact(*_args, **_kwargs):
        calls["get"] += 1
        return {"unsafe": True}

    cache._record_miss = _record_miss
    cache._get_exact = _get_exact
    cache._is_semantic_tool = lambda _tool_name: False

    result = await cache.get_tool_result(
        "template_tool",
        {"query": "hello"},
        business_id="biz-1",
        user_id="   ",
    )

    assert result is None
    assert calls == {"miss": 1, "get": 0}


@pytest.mark.asyncio
async def test_response_cache_write_snapshots_mutable_payloads_before_background_task():
    cache = _CaptureResponseCache()
    cache.event = asyncio.Event()
    request = _request()
    scope = CacheScope.from_request(request)
    tool_results = [
        {
            "content": "Evidence content with payment clause words",
            "tool_name": "document_search",
        }
    ]
    context_strategy = ContextStrategyTrace().to_response_dict()
    context_strategy["actual"]["evidence_plan"] = {"nodes": ["do-not-cache"]}
    context_strategy["actual"]["llm_model_label"] = "debug-only"
    result = InternalResponseBundle(
        public=CEResponseData(
            request_id=request.request_id,
            trace_id="trace-1",
            response="Payment clause evidence content answer",
            response_mode="auto",
            context_strategy=context_strategy,
        ),
        tool_messages=tool_results,
    )

    schedule_response_cache_write(
        cache=cache,
        request=request,
        scope=scope,
        result=result,
        service_time=0.1,
        trace_id="trace-1",
    )
    tool_results[0]["content"] = "mutated after scheduling"
    result.public.response = "mutated response"
    context_strategy["actual"]["cache_hit"] = True

    await asyncio.wait_for(cache.event.wait(), timeout=1)
    captured = cache.calls[0]
    assert captured["response"] == "Payment clause evidence content answer"
    assert captured["tool_results"][0]["tool_name"] == "document_search"
    assert "content" not in captured["tool_results"][0]
    assert "mutated after scheduling" not in str(captured["tool_results"])
    assert captured["context_strategy"]["actual"].get("cache_hit") is False
    assert "evidence_plan" not in captured["context_strategy"]["actual"]
    assert "llm_model_label" not in captured["context_strategy"]["actual"]
    assert "grounding_guard_result" not in captured


@pytest.mark.asyncio
async def test_cache_read_failure_fails_open_to_service_response():
    service = _Service()
    cache = _FailingReadResponseCache()
    interceptor = CacheInterceptor(service=service, tiered_cache=cache, enabled=True)
    request = _request()

    result = await interceptor.process_request(request, trace_id="trace-cache-fail")

    assert len(service.calls) == 1
    assert result.public.response == "Fresh answer after cache read failure"
    assert result.public.cache.hit is False
    assert result.public.context_strategy["actual"]["cache_hit"] is False
    assert result.public.execution_warnings[0]["code"] == "CACHE_BYPASSED"
    assert "Cache read failed" in result.public.execution_warnings[0]["message"]


@pytest.mark.asyncio
async def test_cache_interceptor_bypasses_cache_when_session_identity_missing():
    service = _Service(response="Stateless answer")
    cache = _SemanticHitResponseCache()
    interceptor = CacheInterceptor(service=service, tiered_cache=cache, enabled=True)
    request = _request(session_id=None)

    result = await interceptor.process_request(request, trace_id="trace-no-session")

    assert len(service.calls) == 1
    assert cache.get_calls == []
    assert result.public.cache.hit is False
    assert result.public.execution_warnings[0]["code"] == "CACHE_BYPASSED"
    assert "no concrete session_id" in result.public.execution_warnings[0]["message"]


@pytest.mark.asyncio
async def test_cache_interceptor_bypasses_cache_from_execution_policy_skip_cache():
    service = _Service(response="Fresh enrichment answer")
    cache = _SemanticHitResponseCache()
    interceptor = CacheInterceptor(service=service, tiered_cache=cache, enabled=True)
    request = _request(metadata={"execution_policy": {"skip_cache": True}})

    result = await interceptor.process_request(request, trace_id="trace-skip-cache")

    assert len(service.calls) == 1
    assert cache.get_calls == []
    assert result.public.cache.hit is False
    assert result.public.execution_warnings[0]["code"] == "CACHE_BYPASSED"


@pytest.mark.asyncio
async def test_cache_interceptor_routes_semantic_hit_to_semantic_processor():
    primary = _Service(response="Primary answer", recipe_name="conversational_query")
    semantic = _Service(
        response="Semantic continuation answer",
        recipe_name="conversational_semantic_cache_continuation",
    )
    cache = _SemanticHitResponseCache()
    interceptor = CacheInterceptor(
        service=primary,
        semantic_cache_service=semantic,
        tiered_cache=cache,
        enabled=True,
    )
    request = _request(metadata={"session_cache_payload": {"client": "spoofed"}})

    result = await interceptor.process_request(request, trace_id="trace-semantic")

    assert primary.calls == []
    assert len(semantic.calls) == 1
    assert semantic.calls[0][0].metadata["session_cache_payload"] is cache.payload
    assert result.public.response == "Semantic continuation answer"
    assert result.public.cache.hit is True
    assert result.public.cache.tier == "semantic"
    assert result.public.context_strategy["actual"]["cache_hit"] is True
    assert cache.set_calls == []


@pytest.mark.asyncio
async def test_cache_interceptor_rejects_malformed_semantic_payload_as_miss():
    primary = _Service(response="Primary answer")
    semantic = _Service(response="Semantic answer")
    cache = _SemanticHitResponseCache(
        payload={
            "cache_tier": "semantic",
            "response": "Cached earlier answer",
            "tool_results": "not-a-list",
        }
    )
    interceptor = CacheInterceptor(
        service=primary,
        semantic_cache_service=semantic,
        tiered_cache=cache,
        enabled=True,
    )
    request = _request(metadata={"session_cache_payload": {"client": "spoofed"}})

    result = await interceptor.process_request(request, trace_id="trace-semantic-bad")

    assert len(primary.calls) == 1
    assert semantic.calls == []
    assert "session_cache_payload" not in request.metadata
    assert result.public.cache.hit is False
    assert result.public.execution_warnings[0]["code"] == "CACHE_BYPASSED"
    assert "Semantic cache payload rejected" in result.public.execution_warnings[0][
        "message"
    ]


@pytest.mark.asyncio
async def test_cache_interceptor_requires_semantic_processor_for_semantic_hit():
    interceptor = CacheInterceptor(
        service=_Service(response="Primary answer"),
        tiered_cache=_SemanticHitResponseCache(),
        enabled=True,
    )

    with pytest.raises(RuntimeError, match="semantic_cache_service is required"):
        await interceptor.process_request(_request(), trace_id="trace-missing-service")


@pytest.mark.asyncio
async def test_post_llm_hooks_run_without_session_id_without_persistence():
    hook = _Hook()
    persistence = _Persistence()
    phase = DefaultPostLLMExecutor(
        persistence_coordinator=persistence,
        post_turn_hooks=[hook],
        post_turn_hook_timeout_seconds=1.0,
    )
    request = _request(session_id=None)
    pre_llm = PreLLMResult(
        final_messages=[],
        mcp_context=SimpleNamespace(
            response_mode="auto",
            context_strategy=ContextStrategyTrace(),
            _tool_stage_summary={},
        ),
        langchain_memory=None,
    )

    await phase.execute(request, LLMResult(response_text="Answer"), pre_llm, _Tracker())
    tasks = list(phase._inflight_tasks)
    await asyncio_gather(tasks)

    assert persistence.calls == 0
    assert hook.events
    assert hook.events[0][0] == "turn_completed"
    assert hook.events[0][1]["session_id"] is None


@pytest.mark.asyncio
async def test_cache_hit_hook_uses_lightweight_event():
    hook = _Hook()
    interceptor = CacheInterceptor(
        service=object(), enabled=False, post_turn_hooks=[hook]
    )
    request = _request()
    response = CEResponseData(
        request_id=request.request_id,
        trace_id="trace-1",
        response="Cached answer",
        response_mode="auto",
        context_strategy=ContextStrategyTrace().to_response_dict(),
    )
    payload = build_exact_cache_hit_hook_payload(
        request=request,
        trace_id="trace-1",
        tier="exact",
        cached={"tool_results": [{"content": "evidence"}]},
        response=response,
    )

    await run_exact_cache_hit_hooks(
        hooks=interceptor.post_turn_hooks,
        hook_timeout_seconds=interceptor.post_turn_hook_timeout_seconds,
        payload=payload,
    )

    assert hook.events
    assert hook.events[0][0] == "cache_hit_served"
    assert hook.events[0][1]["cache_tier"] == "exact"


def test_post_llm_hook_payload_includes_tool_results_and_full_guard_result():
    phase = DefaultPostLLMExecutor(persistence_coordinator=_Persistence())
    request = _request()
    strategy = ContextStrategyTrace(is_document_scoped=True)
    guard_result = GroundingGuardResult(
        grounding_mode=GroundingMode.DOCUMENT_GROUNDED,
        grounding_passed=True,
        grounding_action=GroundingAction.PASS,
        grounding_reason="document_grounded_evidence_present",
        observed_checks={"zero_evidence": {"usable_evidence_count": 1}},
    )
    pre_llm = PreLLMResult(
        final_messages=[],
        mcp_context=SimpleNamespace(
            response_mode="auto",
            context_strategy=strategy,
            _tool_stage_summary={"selected_tools": ["document_search"]},
            tool_results=[
                {
                    "tool_name": "document_search",
                    "content": "Evidence content",
                    "tool_call_id": "call-1",
                }
            ],
            grounding_guard_result=guard_result.model_dump(mode="json"),
        ),
        langchain_memory=None,
    )

    payload = phase._build_post_turn_hook_payload(
        request=request,
        llm_result=LLMResult(response_text="Answer"),
        pre_llm_result=pre_llm,
        tracker=_Tracker(),
    )

    assert payload["tool_result_count"] == 1
    assert payload["tool_results"][0]["tool_name"] == "document_search"
    assert (
        payload["grounding_guard_result"]["observed_checks"]["zero_evidence"][
            "usable_evidence_count"
        ]
        == 1
    )


async def asyncio_gather(tasks):
    if tasks:
        import asyncio

        await asyncio.gather(*tasks)
