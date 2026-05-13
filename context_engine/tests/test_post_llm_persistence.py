from types import SimpleNamespace

import pytest

from context_engine.models.context_strategy import ContextStrategyTrace
from context_engine.models.phase_results import LLMResult, PreLLMResult
from context_engine.models.request import Request
from context_engine.memory.persistence.persistence_coordinator import PersistenceCoordinator
from context_engine.memory.session_memory.inmemory_session_memory_store import InMemorySessionMemoryStore
from context_engine.memory.session_memory.redis_session_memory_store import RedisSessionMemoryStore
from context_engine.phases.post_llm.default_post_llm_phase import DefaultPostLLMPhase
from context_engine.models.session import ChatMessage


class DummySummaryStore:
	def __init__(self, succeed: bool = False):
		self.succeed=succeed
		self.calls=0

	def update_summaries(self, mcp_context):
		self.calls += 1
		return self.succeed


class DummyMemory:
	def __init__(self):
		self.chat_memory=SimpleNamespace(messages=[])


class DummySignalTracker:
	def __init__(self):
		self.calls=[]

	async def track_turn_signals(self, business_id, payload):
		self.calls.append((business_id, payload))


class DummyTracker:
	def __init__(self):
		self.context=SimpleNamespace(
			trace_id="trace-1",
			stage_metadata={
				"kb_refinement": {
					"pass2_token_usage": {"input": 50, "output": 10, "total": 60},
				}
			},
		)


class DummyCoordinator:
	def __init__(self, result):
		self.result=result

	async def persist_turn_async(self, **kwargs):
		return dict(self.result)


def test_redis_message_round_trip_preserves_meta():
	raw=RedisSessionMemoryStore._serialize_msg(
		ChatMessage(role="ai", content="hello", meta={"tools_used": ["document_search"], "document_id": "doc-1"})
	)
	msg=RedisSessionMemoryStore._deserialize_msg(raw)
	assert msg.meta == {"tools_used": ["document_search"], "document_id": "doc-1"}


@pytest.mark.asyncio
async def test_persist_turn_full_mode_keeps_session_and_reports_partial_on_mongo_failure():
	store=InMemorySessionMemoryStore(ttl_seconds=60, max_messages=20, start_background_gc=False)
	summary_store=DummySummaryStore(succeed=False)
	coordinator=PersistenceCoordinator(
		session_memory_store=store,
		summary_store=summary_store,
		language_model=object(),
		compression_enabled=False,
		summary_update_every_n_turns=99,
		mongo_persist_every_n_turns=1,
		mongo_retry_attempts=2,
		max_workers=2,
	)
	request=SimpleNamespace(
		active_tools=["document_search"],
		filters={"document_id": "doc-1"},
		document_filenames=["contract.pdf"],
		domain="all",
		business_id="biz-1",
		data_type="general",
	)
	mcp_context=SimpleNamespace(request=request, session_id="sess-1", kb_context=None, response={})
	try:
		result=await coordinator.persist_turn_async(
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

	context=store.load_context("biz-1", "sess-1", "user-1")
	assert result["session_persisted"] is True
	assert result["summary_persisted"] is False
	assert result["errors"] == ["business_summary_persist_failed"]
	assert context is not None
	assert context.history[-1].meta == {
		"tools_used": ["document_search"],
		"document_id": "doc-1",
		"documents_referenced": ["contract.pdf"],
	}


@pytest.mark.asyncio
async def test_post_llm_phase_emits_turn_signal_payload():
	signal_tracker=DummySignalTracker()
	post_llm=DefaultPostLLMPhase(
		persistence_coordinator=DummyCoordinator({
			"session_persisted": True,
			"summary_persisted": True,
			"total_turns": 7,
			"timings": {},
			"errors": [],
			"skipped_steps": [],
		}),
		turn_signal_tracker=signal_tracker,
		turn_signal_timeout_seconds=1.0,
	)
	request=Request(
		request_id="req-1",
		business_id="biz-1",
		user_id="user-1",
		session_id="sess-1",
		query="Summarize the liability cap",
		filters={"document_id": "doc-1"},
		document_filenames=["contract.pdf"],
		response_mode="summary",
	)
	strategy=ContextStrategyTrace()
	strategy.query_type="analytical"
	strategy.is_document_scoped=True
	strategy.mark_actual(
		cache_tier="tool_cache",
		auto_inserted_tools=["document_search"],
		kb_refinement_triggered=True,
		kb_refinement_accepted=True,
	)
	kb_context=SimpleNamespace(
		trace=[
			SimpleNamespace(entry_id="kb-1"),
			SimpleNamespace(entry_id="kb-2"),
		]
	)
	mcp_context=SimpleNamespace(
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
	pre_llm_result=PreLLMResult(
		final_messages=[],
		mcp_context=mcp_context,
		langchain_memory=DummyMemory(),
		session_context=None,
	)
	llm_result=LLMResult(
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

	assert len(signal_tracker.calls) == 1
	business_id, payload=signal_tracker.calls[0]
	assert business_id == "biz-1"
	assert payload["request_id"] == "req-1"
	assert payload["turn_number"] == 7
	assert payload["query_type"] == "analytical"
	assert payload["document_scoped"] is True
	assert payload["tools_selected"] == ["contract_analyzer"]
	assert payload["tools_auto_inserted"] == ["document_search"]
	assert payload["retrieval_recovery_used"] is True
	assert payload["kb_entry_ids"] == ["kb-1", "kb-2"]
	assert payload["token_usage"]["pass2"]["total"] == 60
	assert payload["token_usage"]["pass1"]["total"] == 330
	assert payload["persistence_status"] == "success"
