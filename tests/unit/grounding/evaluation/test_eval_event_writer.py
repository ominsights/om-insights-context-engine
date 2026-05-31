import pytest

from context_engine.grounding.evaluation.event_store import MongoEvalEventStore
from context_engine.grounding.evaluation.event_writer import EvalEventWriter


class _Store:
	def __init__(self, fail=False):
		self.fail=fail
		self.events=[]

	async def write_event(self, event):
		if self.fail:
			raise RuntimeError("store down")
		self.events.append(event)
		return True


class _Mongo:
	def __init__(self, fail=False):
		self.fail=fail
		self.inserted=[]

	def insert_one(self, collection_name, document):
		if self.fail:
			raise RuntimeError("mongo down")
		self.inserted.append((collection_name, document))
		return "inserted-1"


class _Collection:
	def __init__(self):
		self.indexes=[]

	def create_index(self, keys, **kwargs):
		self.indexes.append((keys, kwargs))
		return "idx"


class _Database(dict):
	def __getitem__(self, collection_name):
		if collection_name not in self:
			self[collection_name]=_Collection()
		return dict.__getitem__(self, collection_name)


class _MongoWithDb(_Mongo):
	def __init__(self):
		super().__init__(fail=False)
		self.db=_Database()


@pytest.mark.asyncio
async def test_eval_event_writer_handles_turn_completed():
	store=_Store()
	writer=EvalEventWriter(event_store=store)

	await writer.handle(event_name="turn_completed", payload={
		"request_id": "req-1",
		"trace_id": "trace-1",
		"business_id": "biz-1",
		"session_id": "sess-1",
		"query": "Question",
		"response_text": "Answer",
		"response_mode": "auto",
		"filters": {"project_id": "project-a"},
		"query_type": "analytical",
		"document_scoped": True,
		"document_ids": ["doc-1"],
		"document_filenames": ["contract.pdf"],
		"kb_entry_ids": ["kb-1", "kb-2"],
		"kb_refinement_triggered": True,
		"kb_refinement_accepted": True,
		"token_usage_by_pass": {
			"pass1": {"input": 100, "output": 20, "total": 120},
			"pass2": {"input": 40, "output": 10, "total": 50},
			"combined": {"input": 140, "output": 30, "total": 170},
		},
		"persistence_status": "success",
		"persistence_mode": "full",
		"context_strategy": {
			"actual": {
				"grounding_mode": "document_grounded",
				"grounding_passed": True,
				"grounding_action": "pass",
				"grounding_reason": "document_grounded_evidence_present",
				"guard_schema_version": "grounding_guard.v1",
				"tool_result_count": 1,
			}
		},
		"tool_stage": {
			"selected_tools": ["evidence_tool"],
			"auto_inserted_tools": ["document_search"],
			"tool_selection_source": "llm",
			"retrieval_recovery_used": True,
		},
	})

	assert len(store.events) == 1
	event=store.events[0]
	assert event.eval_schema_version == "eval.v1"
	assert event.event_name == "turn_completed"
	assert event.grounding_type == "structural"
	assert event.guard_result.grounding_passed is True
	assert event.request_scope["project_id"] == "project-a"
	assert event.query_type == "analytical"
	assert event.document_scoped is True
	assert event.document_ids == ["doc-1"]
	assert event.document_filenames == ["contract.pdf"]
	assert event.kb_entry_ids == ["kb-1", "kb-2"]
	assert event.kb_refinement == {"triggered": True, "accepted": True}
	assert event.token_usage["combined"]["total"] == 170
	assert event.persistence["status"] == "success"
	assert event.tools["auto_inserted_tools"] == ["document_search"]
	assert event.tools["retrieval_recovery_used"] is True


@pytest.mark.asyncio
async def test_eval_event_writer_uses_explicit_guard_result_and_tool_evidence_counts():
	store=_Store()
	writer=EvalEventWriter(event_store=store)

	await writer.handle(event_name="turn_completed", payload={
		"request_id": "req-1",
		"business_id": "biz-1",
		"response_text": "Grounded answer",
		"grounding_guard_result": {
			"grounding_mode": "document_grounded",
			"grounding_passed": True,
			"grounding_action": "pass",
			"grounding_reason": "document_grounded_evidence_present",
			"guard_schema_version": "grounding_guard.v1",
			"observed_checks": {"zero_evidence": {"usable_evidence_count": 2}},
		},
		"tool_results": [
			{"tool_name": "document_search", "content": "Evidence A"},
			{"tool_name": "document_search", "content": "Evidence B"},
		],
	})

	event=store.events[0]
	assert event.evidence_counts["tool_result_count"] == 2
	assert event.evidence_counts["usable_evidence_count"] == 2
	assert event.evidence_excerpt == "Evidence A\n\nEvidence B"
	assert event.tools["executed_tools"] == ["document_search"]


@pytest.mark.asyncio
async def test_eval_event_writer_bounds_answer_text_capture():
	store=_Store()
	writer=EvalEventWriter(
		event_store=store,
		max_answer_chars=1000,
		max_evidence_excerpt_chars=10,
	)

	await writer.handle(event_name="turn_completed", payload={
		"request_id": "req-1",
		"business_id": "biz-1",
		"response_text": "A" * 1500,
		"tool_results": [{"tool_name": "document_search", "content": "Evidence content"}],
	})

	event=store.events[0]
	assert len(event.answer_text) == 1000
	assert event.evidence_excerpt == "Evidence c"


@pytest.mark.asyncio
async def test_eval_event_writer_allows_capture_to_be_disabled_with_zero_limits():
	store=_Store()
	writer=EvalEventWriter(
		event_store=store,
		max_answer_chars=0,
		max_evidence_excerpt_chars=0,
	)

	await writer.handle(event_name="turn_completed", payload={
		"request_id": "req-1",
		"business_id": "biz-1",
		"response_text": "Answer",
		"tool_results": [{"tool_name": "document_search", "content": "Evidence content"}],
	})

	event=store.events[0]
	assert event.answer_text is None
	assert event.evidence_excerpt is None


@pytest.mark.asyncio
async def test_eval_event_writer_handles_cache_hit_served():
	store=_Store()
	writer=EvalEventWriter(event_store=store)

	await writer.handle(event_name="cache_hit_served", payload={
		"request_id": "req-1",
		"business_id": "biz-1",
		"response_text": "Cached",
		"cache_tier": "exact",
		"grounding_guard_result": {
			"grounding_mode": "general_reasoning",
			"grounding_passed": False,
			"grounding_action": "would_revalidate_cache",
			"grounding_reason": "cache_entry_missing_guard_metadata",
			"guard_schema_version": "grounding_guard.v1",
		},
	})

	assert len(store.events) == 1
	assert store.events[0].event_name == "cache_hit_served"
	assert store.events[0].cache_tier == "exact"
	assert store.events[0].guard_result.grounding_action == "would_revalidate_cache"


@pytest.mark.asyncio
async def test_eval_event_writer_reconstructs_cache_hit_guard_result_from_context_strategy():
	store=_Store()
	writer=EvalEventWriter(event_store=store)

	await writer.handle(event_name="cache_hit_served", payload={
		"request_id": "req-cache",
		"business_id": "biz-1",
		"cache_tier": "exact",
		"context_strategy": {
			"actual": {
				"grounding_mode": "document_grounded",
				"grounding_passed": True,
				"grounding_action": "pass",
				"grounding_reason": "document_grounded_evidence_present",
				"guard_schema_version": "grounding_guard.v1",
			}
		},
	})

	event=store.events[0]
	assert event.guard_result is not None
	assert event.guard_result.grounding_mode == "document_grounded"
	assert event.guard_result.grounding_passed is True


@pytest.mark.asyncio
async def test_eval_event_writer_disabled_skips():
	store=_Store()
	writer=EvalEventWriter(event_store=store, enabled=False)

	await writer.handle(event_name="turn_completed", payload={"business_id": "biz-1"})

	assert store.events == []


@pytest.mark.asyncio
async def test_eval_event_writer_fail_open_does_not_log_raw_answer(caplog):
	store=_Store(fail=True)
	writer=EvalEventWriter(event_store=store)

	await writer.handle(event_name="turn_completed", payload={
		"request_id": "req-1",
		"business_id": "biz-1",
		"response_text": "SECRET RAW ANSWER",
	})

	assert "SECRET RAW ANSWER" not in caplog.text


@pytest.mark.asyncio
async def test_mongo_eval_event_store_fail_open():
	store=MongoEvalEventStore(mongo_adapter=_Mongo(fail=True), collection_name="eval_events")
	writer=EvalEventWriter(event_store=store)

	await writer.handle(event_name="turn_completed", payload={
		"request_id": "req-1",
		"business_id": "biz-1",
		"response_text": "Answer",
	})

	# No exception is the contract; store failure is swallowed.
	assert True


@pytest.mark.asyncio
async def test_mongo_eval_event_store_creates_ttl_and_query_indexes():
	mongo=_MongoWithDb()
	store=MongoEvalEventStore(mongo_adapter=mongo, collection_name="eval_events")
	writer=EvalEventWriter(event_store=store)

	await writer.handle(event_name="turn_completed", payload={
		"request_id": "req-1",
		"business_id": "biz-1",
		"response_text": "Answer",
	})

	indexes=mongo.db["eval_events"].indexes
	assert ([("created_at", 1)], {"expireAfterSeconds": 7776000, "background": True}) in indexes
	assert ([("business_id", 1), ("created_at", -1)], {"background": True}) in indexes
	assert ([("request_id", 1)], {"background": True, "sparse": True}) in indexes
	assert ([("grounding_type", 1), ("created_at", -1)], {"background": True}) in indexes
