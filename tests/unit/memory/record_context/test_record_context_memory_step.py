from types import SimpleNamespace

import pytest

from context_engine.memory.record_context import InMemoryRecordContextMemoryStore
from context_engine.models.request import Request
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.steps.pre_llm.record_context_memory import RecordContextMemoryStep


def _record_request(*, record_context=None, hash_value="hash-123", scope_id="matter-1"):
	return Request(
		request_id="req-123",
		business_id="biz-123",
		user_id="user-123",
		session_id="session-123",
		query="Explain the matter",
		metadata={
			"scope_mode": "record",
			"record_context_hash": hash_value,
			"record_context_version": "ask_ai_record_context_v1",
			"record_scope": {"domain": "legal", "kind": "matter", "id": scope_id},
		},
		record_context=record_context or {},
	)


@pytest.mark.asyncio
async def test_record_context_memory_step_stores_then_hydrates_same_session_context():
	store=InMemoryRecordContextMemoryStore(ttl_seconds=60)
	step=RecordContextMemoryStep(store)
	record_context={
		"source_blocks": [{
			"source_type": "record_details",
			"label": "Matter details",
			"content": "Respondents:\n1. Alpha\n2. Beta",
			"count": 1,
		}]
	}
	first_context=PipelineContext(request=_record_request(record_context=record_context), tracker=SimpleNamespace())

	await step.execute(first_context)

	assert first_context.record_context_memory["status"] == "stored"
	followup=_record_request(record_context={})
	followup_context=PipelineContext(request=followup, tracker=SimpleNamespace())

	await step.execute(followup_context)

	assert followup.record_context == record_context
	assert followup_context.record_context_memory["status"] == "hydrated"
	assert followup_context.record_context_memory["source"] == "hot_session_memory"


@pytest.mark.asyncio
async def test_record_context_memory_step_does_not_hydrate_mismatched_record_scope():
	store=InMemoryRecordContextMemoryStore(ttl_seconds=60)
	step=RecordContextMemoryStep(store)
	record_context={
		"source_blocks": [{
			"source_type": "record_details",
			"label": "Matter details",
			"content": "Matter 1 details",
			"count": 1,
		}]
	}

	await step.execute(PipelineContext(request=_record_request(record_context=record_context), tracker=SimpleNamespace()))
	other=_record_request(record_context={}, scope_id="matter-2")
	other_context=PipelineContext(request=other, tracker=SimpleNamespace())

	await step.execute(other_context)

	assert other.record_context == {}
	assert other_context.record_context_memory["status"] == "stale_or_mismatch"


@pytest.mark.asyncio
async def test_record_context_memory_step_marks_stored_scope_miss_to_skip_session_persistence():
	store=InMemoryRecordContextMemoryStore(ttl_seconds=60)
	step=RecordContextMemoryStep(store)
	followup=_record_request(record_context={})
	followup.metadata["record_context_source"]="stored_session_scope"
	followup_context=PipelineContext(request=followup, tracker=SimpleNamespace())

	await step.execute(followup_context)

	assert followup_context.record_context_memory["status"] == "miss"
	assert followup.metadata["record_context_memory_skip_session_persistence"] is True


@pytest.mark.asyncio
async def test_record_context_memory_step_clears_on_scope_exit():
	store=InMemoryRecordContextMemoryStore(ttl_seconds=60)
	step=RecordContextMemoryStep(store)
	record_context={
		"source_blocks": [{
			"source_type": "record_details",
			"label": "Matter details",
			"content": "Matter details",
			"count": 1,
		}]
	}

	await step.execute(PipelineContext(request=_record_request(record_context=record_context), tracker=SimpleNamespace()))
	general=Request(
		request_id="req-456",
		business_id="biz-123",
		user_id="user-123",
		session_id="session-123",
		query="General question",
		metadata={"scope_mode": "general"},
	)
	general_context=PipelineContext(request=general, tracker=SimpleNamespace())

	await step.execute(general_context)

	assert general_context.record_context_memory["status"] == "cleared"
	assert store.load(business_id="biz-123", user_id="user-123", session_id="session-123") is None
