from types import SimpleNamespace
import json

import pytest
import asyncio

from context_engine.models.context_strategy import ContextStrategyTrace
from context_engine.models.phase_results import LLMResult, PreLLMResult
from context_engine.models.request import Request
from context_engine.memory.persistence.persistence_coordinator import (
    PersistenceCoordinator,
)
from context_engine.memory.session_memory.inmemory_session_memory_store import (
    InMemorySessionMemoryStore,
)
from context_engine.memory.session_memory.redis_session_memory_store import (
    RedisSessionMemoryStore,
)
from context_engine.pipeline.executors.post_llm.default_post_llm_executor import (
    DefaultPostLLMExecutor,
)
from context_engine.models.session import ChatMessage


class DummySessionCheckpointStore:
    def __init__(self, succeed: bool = False):
        self.succeed = succeed
        self.calls = 0

    def upsert_checkpoint(self, mcp_context):
        self.calls += 1
        return self.succeed


class DummyMemory:
    def __init__(self):
        self.chat_memory = SimpleNamespace(messages=[])


class DummyKBUsageTracker:
    def __init__(self):
        self.calls = []

    async def track_kb_usage(self, business_id, entry_ids):
        self.calls.append((business_id, entry_ids))


class DummyTracker:
    def __init__(self):
        self.stages = []
        self.context = SimpleNamespace(
            trace_id="trace-1",
            stage_metadata={
                "kb_refinement": {
                    "pass2_token_usage": {"input": 50, "output": 10, "total": 60},
                }
            },
        )

    def start_stage(self, name):
        self.stages.append(("start", name))

    def end_stage(self, name, metadata=None):
        self.stages.append(("end", name, metadata or {}))


class DummyCoordinator:
    def __init__(self, result):
        self.result = result
        self.calls = 0
        self.kwargs = []

    async def persist_turn_async(self, **kwargs):
        self.calls += 1
        self.kwargs.append(kwargs)
        return dict(self.result)


class SlowCoordinator:
    def __init__(self):
        self.calls = 0

    async def persist_turn_async(self, **kwargs):
        self.calls += 1
        await asyncio.sleep(0.1)
        return {"session_persisted": True}


class CaptureHook:
    def __init__(self):
        self.events = []

    async def handle(self, *, event_name, payload):
        self.events.append((event_name, payload))


def test_redis_message_round_trip_preserves_meta():
    raw = RedisSessionMemoryStore._serialize_msg(
        ChatMessage(
            role="ai",
            content="hello",
            meta={"tools_used": ["document_search"], "document_id": "doc-1"},
        )
    )
    msg = RedisSessionMemoryStore._deserialize_msg(raw)
    assert msg.meta == {"tools_used": ["document_search"], "document_id": "doc-1"}


def test_redis_meta_mapping_serializes_scope_ledger_for_hash_storage():
    scope_ledger = [{"scope_type": "explicit_empty", "document_ids": []}]

    encoded = RedisSessionMemoryStore._encode_meta_mapping({
        "turn_count": 2,
        "scope_ledger": scope_ledger,
    })
    decoded = RedisSessionMemoryStore._decode_meta_mapping({
        "turn_count": str(encoded["turn_count"]),
        "scope_ledger": encoded["scope_ledger"],
    })

    assert encoded["scope_ledger"] == json.dumps(scope_ledger, ensure_ascii=False, separators=(",", ":"))
    assert decoded["scope_ledger"] == scope_ledger
    assert decoded["turn_count"] == "2"


@pytest.mark.asyncio
async def test_persist_turn_full_mode_keeps_session_and_reports_partial_on_mongo_failure():
    store = InMemorySessionMemoryStore(
        ttl_seconds=60, max_messages=20, start_background_gc=False
    )
    session_checkpoint_store = DummySessionCheckpointStore(succeed=False)
    coordinator = PersistenceCoordinator(
        session_memory_store=store,
        session_checkpoint_store=session_checkpoint_store,
        language_model=object(),
        compression_enabled=False,
        summary_update_every_n_turns=99,
        mongo_persist_every_n_turns=1,
        mongo_retry_attempts=2,
        max_workers=2,
    )
    request = SimpleNamespace(
        active_tools=["document_search"],
        filters={"document_id": "doc-1"},
        document_filenames=["contract.pdf"],
        domain="all",
        business_id="biz-1",
        data_type="general",
    )
    mcp_context = SimpleNamespace(
        request=request, session_id="sess-1", kb_context=None, response={}
    )
    try:
        result = await coordinator.persist_turn_async(
            business_id="biz-1",
            session_id="sess-1",
            user_id="user-1",
            user_query="Find the liability cap",
            ai_response="The liability cap is described in clause 4.2.",
            langchain_memory=DummyMemory(),
            mcp_context=mcp_context,
            session_context=None,
            mode="full",
        )
    finally:
        coordinator._executor.shutdown(wait=False, cancel_futures=True)

    context = store.load_context("biz-1", "sess-1", "user-1")
    assert result["session_persisted"] is True
    assert result["session_checkpoint_persisted"] is False
    assert result["errors"] == ["session_checkpoint_persist_failed"]
    assert context is not None
    assert context.history[-1].meta["tools_used"] == ["document_search"]
    assert context.history[-1].meta["document_id"] == "doc-1"
    assert context.history[-1].meta["documents_referenced"] == ["contract.pdf"]
    assert context.history[-1].meta["scope"]["scope_type"] == "document"
    assert context.history[-1].meta["scope"]["document_id"] == "doc-1"
    assert context.history[-1].meta["scope_source"] == "request_filters"


@pytest.mark.asyncio
async def test_post_llm_executor_tracks_kb_usage_without_raw_runtime_storage_in_bs():
    kb_usage_tracker = DummyKBUsageTracker()
    post_llm = DefaultPostLLMExecutor(
        persistence_coordinator=DummyCoordinator(
            {
                "session_persisted": True,
                "session_checkpoint_persisted": True,
                "total_turns": 7,
                "timings": {},
                "errors": [],
                "skipped_steps": [],
            }
        ),
        kb_usage_tracker=kb_usage_tracker,
        kb_usage_timeout_seconds=1.0,
    )
    request = Request(
        request_id="req-1",
        business_id="biz-1",
        user_id="user-1",
        session_id="sess-1",
        query="Summarize the liability cap",
        filters={"document_id": "doc-1"},
        document_filenames=["contract.pdf"],
        response_mode="summary",
    )
    strategy = ContextStrategyTrace()
    strategy.query_type = "analytical"
    strategy.is_document_scoped = True
    strategy.mark_actual(
        cache_tier="tool_cache",
        auto_inserted_tools=["document_search"],
        kb_refinement_triggered=True,
        kb_refinement_accepted=True,
    )
    kb_context = SimpleNamespace(
        trace=[
            SimpleNamespace(entry_id="kb-1"),
            SimpleNamespace(entry_id="kb-2"),
        ]
    )
    mcp_context = SimpleNamespace(
        kb_context=kb_context,
        context_strategy=strategy,
        response_mode="summary",
        _tool_stage_summary={
            "selected_tools": ["contract_analyzer"],
            "tool_selection_source": "llm",
            "auto_inserted_tools": ["document_search"],
            "tools_empty_result": [],
            "retrieval_recovery_used": True,
        },
    )
    pre_llm_result = PreLLMResult(
        final_messages=[],
        mcp_context=mcp_context,
        langchain_memory=DummyMemory(),
        session_context=None,
    )
    llm_result = LLMResult(
        response_text="Clause 4.2 caps liability at USD 50,000.",
        token_usage={"input": 300, "output": 90, "total": 390},
    )

    await post_llm._persist_turn_background(
        request=request,
        llm_result=llm_result,
        pre_llm_result=pre_llm_result,
        tracker=DummyTracker(),
        mode="full",
    )

    assert len(kb_usage_tracker.calls) == 1
    business_id, entry_ids = kb_usage_tracker.calls[0]
    assert business_id == "biz-1"
    assert entry_ids == ["kb-1", "kb-2"]


@pytest.mark.asyncio
async def test_post_llm_executor_tracks_kb_usage_even_without_saved_session():
    kb_usage_tracker = DummyKBUsageTracker()
    coordinator = DummyCoordinator({})
    post_llm = DefaultPostLLMExecutor(
        persistence_coordinator=coordinator,
        kb_usage_tracker=kb_usage_tracker,
        kb_usage_timeout_seconds=1.0,
    )
    request = Request(
        request_id="req-no-session",
        business_id="biz-1",
        user_id="user-1",
        session_id=None,
        query="Use KB but do not persist a session",
    )
    kb_context = SimpleNamespace(trace=[SimpleNamespace(entry_id="kb-1")])
    pre_llm_result = PreLLMResult(
        final_messages=[],
        mcp_context=SimpleNamespace(kb_context=kb_context),
        langchain_memory=DummyMemory(),
        session_context=None,
    )

    await post_llm._persist_turn_background(
        request=request,
        llm_result=LLMResult(response_text="Answer"),
        pre_llm_result=pre_llm_result,
        tracker=DummyTracker(),
        mode="full",
    )

    assert coordinator.calls == 0
    assert kb_usage_tracker.calls == [("biz-1", ["kb-1"])]


@pytest.mark.asyncio
async def test_post_llm_backpressure_schedules_essential_mode():
    coordinator = DummyCoordinator(
        {
            "session_persisted": True,
            "session_checkpoint_persisted": False,
            "timings": {},
            "errors": [],
            "skipped_steps": ["session_checkpoint"],
        }
    )
    post_llm = DefaultPostLLMExecutor(
        persistence_coordinator=coordinator,
        max_inflight_tasks=1,
    )
    blocker = asyncio.create_task(asyncio.sleep(30))
    post_llm._inflight_tasks.add(blocker)
    request = Request(
        request_id="req-backpressure",
        business_id="biz-1",
        user_id="user-1",
        session_id="sess-1",
        query="Persist this turn",
    )
    pre_llm_result = PreLLMResult(
        final_messages=[],
        mcp_context=SimpleNamespace(kb_context=None),
        langchain_memory=DummyMemory(),
        session_context=None,
    )

    try:
        await post_llm.execute(
            request=request,
            llm_result=LLMResult(response_text="Answer"),
            pre_llm_result=pre_llm_result,
            tracker=DummyTracker(),
        )
        background_tasks = [
            task for task in list(post_llm._inflight_tasks) if task is not blocker
        ]
        if background_tasks:
            await asyncio.gather(*background_tasks)
    finally:
        blocker.cancel()
        post_llm._inflight_tasks.discard(blocker)

    assert coordinator.calls == 1
    assert coordinator.kwargs[0]["mode"] == "essential"


@pytest.mark.asyncio
async def test_post_llm_skips_session_persistence_for_degraded_record_context_memory():
    coordinator = DummyCoordinator({"session_persisted": True})
    post_llm = DefaultPostLLMExecutor(persistence_coordinator=coordinator)
    request = Request(
        request_id="req-record-memory-miss",
        business_id="biz-1",
        user_id="user-1",
        session_id="sess-1",
        query="Explain that again",
        metadata={"record_context_memory_skip_session_persistence": True},
    )
    pre_llm_result = PreLLMResult(
        final_messages=[],
        mcp_context=SimpleNamespace(kb_context=None),
        langchain_memory=DummyMemory(),
        session_context=None,
    )

    await post_llm.execute(
        request=request,
        llm_result=LLMResult(response_text="Degraded answer"),
        pre_llm_result=pre_llm_result,
        tracker=DummyTracker(),
    )
    tasks = list(post_llm._inflight_tasks)
    if tasks:
        await asyncio.gather(*tasks)

    assert coordinator.calls == 0


@pytest.mark.asyncio
async def test_post_llm_record_context_skip_wins_over_backpressure():
    coordinator = DummyCoordinator({"session_persisted": True})
    post_llm = DefaultPostLLMExecutor(
        persistence_coordinator=coordinator,
        max_inflight_tasks=1,
    )
    blocker = asyncio.create_task(asyncio.sleep(30))
    post_llm._inflight_tasks.add(blocker)
    request = Request(
        request_id="req-record-memory-miss-backpressure",
        business_id="biz-1",
        user_id="user-1",
        session_id="sess-1",
        query="Explain that again",
        metadata={"record_context_memory_skip_session_persistence": True},
    )
    pre_llm_result = PreLLMResult(
        final_messages=[],
        mcp_context=SimpleNamespace(kb_context=None),
        langchain_memory=DummyMemory(),
        session_context=None,
    )

    try:
        await post_llm.execute(
            request=request,
            llm_result=LLMResult(response_text="Degraded answer"),
            pre_llm_result=pre_llm_result,
            tracker=DummyTracker(),
        )
        background_tasks = [
            task for task in list(post_llm._inflight_tasks) if task is not blocker
        ]
        if background_tasks:
            await asyncio.gather(*background_tasks)
    finally:
        blocker.cancel()
        post_llm._inflight_tasks.discard(blocker)

    assert coordinator.calls == 0


@pytest.mark.asyncio
async def test_post_llm_background_timeout_still_runs_hooks_with_failed_status():
    hook = CaptureHook()
    post_llm = DefaultPostLLMExecutor(
        persistence_coordinator=SlowCoordinator(),
        timeout_seconds=0.01,
        post_turn_hooks=[hook],
        post_turn_hook_timeout_seconds=1.0,
    )
    request = Request(
        request_id="req-timeout",
        business_id="biz-1",
        user_id="user-1",
        session_id="sess-1",
        query="Persist slowly",
    )
    pre_llm_result = PreLLMResult(
        final_messages=[],
        mcp_context=SimpleNamespace(
            kb_context=None,
            response_mode="auto",
            context_strategy=ContextStrategyTrace(),
            _tool_stage_summary={},
        ),
        langchain_memory=DummyMemory(),
        session_context=None,
    )
    hook_payload = post_llm._build_post_turn_hook_payload(
        request=request,
        llm_result=LLMResult(response_text="Answer"),
        pre_llm_result=pre_llm_result,
        tracker=DummyTracker(),
    )

    await post_llm._persist_turn_background(
        request=request,
        llm_result=LLMResult(response_text="Answer"),
        pre_llm_result=pre_llm_result,
        tracker=DummyTracker(),
        mode="full",
        hook_payload=hook_payload,
    )

    assert hook.events
    assert hook.events[0][0] == "turn_completed"
    assert hook.events[0][1]["persistence_status"] == "failed"
    assert hook.events[0][1]["persistence_result"]["session_persisted"] is False


@pytest.mark.asyncio
async def test_post_llm_execute_does_not_skip_kb_usage_when_no_session_or_hooks():
    kb_usage_tracker = DummyKBUsageTracker()
    coordinator = DummyCoordinator({})
    post_llm = DefaultPostLLMExecutor(
        persistence_coordinator=coordinator,
        kb_usage_tracker=kb_usage_tracker,
        kb_usage_timeout_seconds=1.0,
        post_turn_hooks=[],
    )
    request = Request(
        request_id="req-kb-only",
        business_id="biz-1",
        user_id="user-1",
        session_id=None,
        query="Use KB but no session",
    )
    pre_llm_result = PreLLMResult(
        final_messages=[],
        mcp_context=SimpleNamespace(
            kb_context=SimpleNamespace(trace=[SimpleNamespace(entry_id="kb-1")])
        ),
        langchain_memory=DummyMemory(),
        session_context=None,
    )

    await post_llm.execute(
        request=request,
        llm_result=LLMResult(response_text="Answer"),
        pre_llm_result=pre_llm_result,
        tracker=DummyTracker(),
    )
    tasks = list(post_llm._inflight_tasks)
    if tasks:
        await asyncio.gather(*tasks)

    assert coordinator.calls == 0
    assert kb_usage_tracker.calls == [("biz-1", ["kb-1"])]
