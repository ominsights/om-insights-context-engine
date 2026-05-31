import asyncio
import json
from types import SimpleNamespace

import pytest

from context_engine.grounding.evaluation.semantic_judge import SemanticGroundingEvalHook


class _Store:
	def __init__(self):
		self.events=[]

	async def write_event(self, event):
		self.events.append(event)
		return True


class _LLM:
	model_name="fast-test-model"

	def __init__(self, content, delay=0):
		self.content=content
		self.delay=delay
		self.calls=[]

	async def ainvoke(self, messages):
		self.calls.append(messages)
		if self.delay:
			await asyncio.sleep(self.delay)
		return SimpleNamespace(content=self.content)


def _payload(**overrides):
	data={
		"event_name": "turn_completed",
		"request_id": "req-1",
		"trace_id": "trace-1",
		"business_id": "biz-1",
		"user_id": "user-1",
		"session_id": "sess-1",
		"query": "What is the payment term?",
		"response_text": "The agreement requires payment within 30 days.",
		"filters": {"document_id": "doc-1"},
		"document_scoped": True,
		"document_ids": ["doc-1"],
		"execution_policy": {"semantic_grounding_mode": "observe"},
		"context_strategy": {
			"actual": {
				"grounding_mode": "document_grounded",
				"grounding_passed": True,
				"grounding_action": "pass",
				"grounding_reason": "document_grounded_evidence_present",
				"guard_schema_version": "grounding_guard.v1",
			}
		},
		"tool_stage": {"selected_tools": ["document_search"]},
		"tool_results": [
			{
				"tool_name": "document_search",
				"content": json.dumps({
					"success": True,
					"document_scoped": True,
					"document_id": "doc-1",
					"data": {"raw_chunks": [{"content": "Payment is due within 30 days."}]},
				}),
			}
		],
	}
	data.update(overrides)
	return data


def _hook(*, enabled=True, content=None, delay=0, timeout_seconds=1.0):
	store=_Store()
	llm=_LLM(content if content is not None else json.dumps({
		"verdict": "grounded",
		"confidence": 0.91,
		"supported_claim_count": 1,
		"unsupported_claims": [],
		"evidence_gaps": [],
	}), delay=delay)
	return SemanticGroundingEvalHook(
		event_store=store,
		llm_model=llm,
		enabled=enabled,
		timeout_seconds=timeout_seconds,
	), store, llm


@pytest.mark.asyncio
async def test_semantic_grounding_judge_skips_when_config_disabled():
	hook, store, llm=_hook(enabled=False)

	await hook.handle(event_name="turn_completed", payload=_payload())

	assert store.events == []
	assert llm.calls == []


@pytest.mark.asyncio
async def test_semantic_grounding_judge_skips_without_request_policy_opt_in():
	hook, store, llm=_hook()

	await hook.handle(
		event_name="turn_completed",
		payload=_payload(execution_policy={}),
	)

	assert store.events == []
	assert llm.calls == []


@pytest.mark.asyncio
async def test_semantic_grounding_judge_skips_general_reasoning_and_cache_hits():
	hook, store, llm=_hook()

	await hook.handle(
		event_name="turn_completed",
		payload=_payload(context_strategy={"actual": {"grounding_mode": "general_reasoning"}}),
	)
	await hook.handle(event_name="cache_hit_served", payload=_payload(cache_tier="exact"))

	assert store.events == []
	assert llm.calls == []


@pytest.mark.asyncio
async def test_semantic_grounding_judge_writes_semantic_eval_event_for_opt_in_document_turn():
	hook, store, llm=_hook()

	await hook.handle(event_name="turn_completed", payload=_payload())

	assert len(store.events) == 1
	event=store.events[0]
	assert event.grounding_type == "semantic"
	assert event.semantic_judge.verdict == "grounded"
	assert event.semantic_judge.confidence == 0.91
	assert event.semantic_judge.model_label == "fast-test-model"
	assert event.evidence_counts["usable_evidence_count"] == 1
	assert event.evidence_refs["document_ids"] == ["doc-1"]
	assert llm.calls
	assert "legal-document" not in llm.calls[0][0].content


@pytest.mark.asyncio
async def test_semantic_grounding_judge_malformed_json_fails_open_with_inconclusive_event():
	hook, store, _llm=_hook(content="not json")

	await hook.handle(event_name="turn_completed", payload=_payload())

	assert len(store.events) == 1
	result=store.events[0].semantic_judge
	assert result.verdict == "inconclusive"
	assert "JSONDecodeError" in result.error


@pytest.mark.asyncio
async def test_semantic_grounding_judge_timeout_fails_open_with_inconclusive_event():
	hook, store, _llm=_hook(delay=0.05, timeout_seconds=0.01)

	await hook.handle(event_name="turn_completed", payload=_payload())

	assert len(store.events) == 1
	result=store.events[0].semantic_judge
	assert result.verdict == "inconclusive"
	assert result.error == "timeout"
