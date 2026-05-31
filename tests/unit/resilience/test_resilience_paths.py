"""Focused resilience-path tests for fail-open runtime behavior."""

import asyncio

import httpx

from context_engine.adapters.business_service.knowledge_base_client import BusinessServiceKnowledgeBaseClient
from context_engine.memory.context_loading.parallel_context_loader import ParallelContextLoader
from context_engine.memory.session_memory.redis_session_memory_store import RedisSessionMemoryStore
from context_engine.models.context_strategy import ContextPlan
from context_engine.models.request import Request
from context_engine.models.session import ChatMessage, SessionContext


def _request(**overrides) -> Request:
	data = {
		"request_id": "req-1",
		"business_id": "biz-1",
		"user_id": "user-1",
		"session_id": "sess-1",
		"query": "Use KB if available",
		"metadata": {},
		"filters": {},
	}
	data.update(overrides)
	return Request(**data)


class _SessionCheckpointStore:
	def get_recent_cross_session_checkpoints(self, *_args, **_kwargs):
		return []


class _SlowKBClient:
	async def load_kb_entries(self, **_kwargs):
		await asyncio.sleep(0.1)
		return [{"entry_id": "late"}]

	async def load_auto_apply_ambient_entries(self, **_kwargs):
		await asyncio.sleep(0.1)
		return [{"entry_id": "late"}]


class _Response:
	def __init__(self, status_code=200, payload=None):
		self.status_code = status_code
		self._payload = payload or {"data": {"entries": []}}

	def json(self):
		return self._payload


class _Transport:
	def __init__(self, outcomes):
		self.outcomes = list(outcomes)
		self.calls = []

	async def post_json(self, path, *, payload, timeout=None):
		self.calls.append({"path": path, "payload": payload, "timeout": timeout})
		outcome = self.outcomes.pop(0)
		if isinstance(outcome, Exception):
			raise outcome
		return outcome


class _UnavailableRedis:
	def ping(self):
		raise RuntimeError("redis down")


def test_parallel_context_loader_degrades_when_kb_load_times_out():
	loader = ParallelContextLoader(
		session_checkpoint_store=_SessionCheckpointStore(),
		knowledge_base_client=_SlowKBClient(),
		timeout=0.01,
	)

	result = asyncio.run(loader.load_all(
		request=_request(metadata={"kb_entry_ids": ["kb-1"]}),
		context_needs=ContextPlan(candidate_kb_needed=True),
	))

	assert result.kb_entries == []
	assert result.errors == ["kb_entries timed out after 0.01s"]
	assert result.load_times["kb_entries"] == 0.01


def test_kb_client_non_200_response_returns_empty_entries():
	client = BusinessServiceKnowledgeBaseClient(timeout=0.1)
	client.transport = _Transport([_Response(status_code=503)])

	entries = asyncio.run(client.load_kb_entries(business_id="biz-1", entry_ids=["kb-1"]))

	assert entries == []
	assert len(client.transport.calls) == 1


def test_kb_client_retries_transient_connection_failures_before_success():
	client = BusinessServiceKnowledgeBaseClient(timeout=0.1)
	client.transport = _Transport([
		httpx.ConnectError("first connect failed"),
		httpx.ConnectError("second connect failed"),
		_Response(payload={"data": {"entries": [{"entry_id": "kb-1", "entry_type": "policy"}]}}),
	])

	entries = asyncio.run(client.load_kb_entries(business_id="biz-1", entry_ids=["kb-1"]))

	assert entries == [{"entry_id": "kb-1", "entry_type": "policy"}]
	assert len(client.transport.calls) == 3
	assert [call["timeout"] for call in client.transport.calls] == [0.1, 0.2, 0.30000000000000004]


def test_redis_session_memory_store_uses_inmemory_fallback_when_redis_is_down():
	store = RedisSessionMemoryStore(_UnavailableRedis(), ttl_seconds=60, max_messages=10)
	context = SessionContext(
		business_id="biz-1",
		session_id="sess-1",
		user_id="user-1",
		history=[ChatMessage(role="human", content="hello")],
		meta={"turn_count": "1"},
	)

	store.save_context(context)
	loaded = store.load_context("biz-1", "sess-1", "user-1")

	assert loaded is not None
	assert loaded.history[0].content == "hello"
	assert loaded.meta["turn_count"] == "1"
