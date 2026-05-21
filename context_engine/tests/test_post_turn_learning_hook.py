import asyncio
import json
from types import SimpleNamespace

import pytest

from context_engine.learning import PostTurnLearningHook


class _Client:
	def __init__(self, raises: Exception | None = None):
		self.raises=raises
		self.calls=[]

	async def record_learning_observations(self, *, business_id, payload, timeout=None):
		self.calls.append({"business_id": business_id, "payload": payload, "timeout": timeout})
		if self.raises:
			raise self.raises


class _LLM:
	def __init__(self, content: str, delay: float = 0):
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
		"conversation_id": "conv-1",
		"query": "Please always give concise source-linked summaries.",
		"response_text": "Understood. I will keep summaries concise and source-linked.",
		"document_ids": ["doc-1"],
		"document_filenames": ["agreement.pdf"],
		"active_tools": ["document_search"],
		"tool_stage": {"selected_tools": ["document_search"]},
		"tool_results": [{"tool_name": "document_search", "content": "Clause 4.2 requires 90 days notice."}],
		"kb_entry_ids": [],
	}
	data.update(overrides)
	return data


def _candidate_payload(count=1):
	return json.dumps({
		"candidates": [
			{
				"scope": "user",
				"type": "preference",
				"text": f"User prefers concise source-linked summaries {index}.",
				"confidence": 0.82,
				"source_type": "user_explicit",
				"evidence": {"document_ids": ["doc-1"], "source_refs": ["clause-4.2"]},
			}
			for index in range(count)
		]
	})


@pytest.mark.asyncio
async def test_post_turn_learning_hook_disabled_does_nothing():
	client=_Client()
	llm=_LLM(_candidate_payload())
	hook=PostTurnLearningHook(learning_client=client, llm_model=llm, enabled=False)

	await hook.handle(event_name="turn_completed", payload=_payload())

	assert llm.calls == []
	assert client.calls == []


@pytest.mark.asyncio
async def test_post_turn_learning_hook_skips_cache_hit_events():
	client=_Client()
	llm=_LLM(_candidate_payload())
	hook=PostTurnLearningHook(learning_client=client, llm_model=llm, enabled=True)

	await hook.handle(event_name="cache_hit_served", payload=_payload(cache_tier="exact"))
	await hook.handle(event_name="turn_completed", payload=_payload(cache_tier="semantic"))

	assert llm.calls == []
	assert client.calls == []


@pytest.mark.asyncio
async def test_post_turn_learning_hook_caps_candidates_and_marks_observed():
	client=_Client()
	llm=_LLM(_candidate_payload(count=5))
	hook=PostTurnLearningHook(
		learning_client=client,
		llm_model=llm,
		enabled=True,
		max_candidates=2,
		timeout_seconds=1.2,
	)

	await hook.handle(event_name="turn_completed", payload=_payload())

	assert len(client.calls) == 1
	call=client.calls[0]
	assert call["business_id"] == "biz-1"
	assert call["timeout"] == 1.2
	assert call["payload"]["mode"] == "observe"
	assert call["payload"]["source"] == "context_engine.post_turn_learning"
	assert len(call["payload"]["candidates"]) == 2
	assert {candidate["status"] for candidate in call["payload"]["candidates"]} == {"observed"}
	assert call["payload"]["candidates"][0]["evidence"]["request_id"] == "req-1"


@pytest.mark.asyncio
async def test_post_turn_learning_hook_bad_json_fails_open():
	client=_Client()
	llm=_LLM("not json")
	hook=PostTurnLearningHook(learning_client=client, llm_model=llm, enabled=True)

	await hook.handle(event_name="turn_completed", payload=_payload())

	assert llm.calls
	assert client.calls == []


@pytest.mark.asyncio
async def test_post_turn_learning_hook_timeout_fails_open():
	client=_Client()
	llm=_LLM(_candidate_payload(), delay=0.2)
	hook=PostTurnLearningHook(
		learning_client=client,
		llm_model=llm,
		enabled=True,
		timeout_seconds=0.01,
	)

	await hook.handle(event_name="turn_completed", payload=_payload())

	assert client.calls == []


@pytest.mark.asyncio
async def test_post_turn_learning_hook_business_service_failure_fails_open():
	client=_Client(raises=RuntimeError("bs down"))
	llm=_LLM(_candidate_payload())
	hook=PostTurnLearningHook(learning_client=client, llm_model=llm, enabled=True)

	await hook.handle(event_name="turn_completed", payload=_payload())

	assert len(client.calls) == 1


@pytest.mark.asyncio
async def test_post_turn_learning_hook_bounds_llm_input_before_extraction():
	client=_Client()
	llm=_LLM(_candidate_payload())
	hook=PostTurnLearningHook(
		learning_client=client,
		llm_model=llm,
		enabled=True,
		max_input_chars=1200,
	)

	await hook.handle(
		event_name="turn_completed",
		payload=_payload(
			query="Q" * 5000,
			response_text="A" * 10000,
			document_ids=[f"doc-{index}-" + ("D" * 200) for index in range(50)],
			document_filenames=[f"file-{index}-" + ("F" * 500) for index in range(50)],
			active_tools=[f"tool-{index}-" + ("T" * 300) for index in range(50)],
			tool_results=[{"tool_name": "document_search", "content": "T" * 10000}],
		),
	)

	assert len(llm.calls) == 1
	assert len(llm.calls[0][1].content) <= 1200


@pytest.mark.asyncio
async def test_post_turn_learning_hook_skips_missing_business_or_user_identity():
	client=_Client()
	llm=_LLM(_candidate_payload())
	hook=PostTurnLearningHook(learning_client=client, llm_model=llm, enabled=True)

	await hook.handle(event_name="turn_completed", payload=_payload(business_id=""))
	await hook.handle(event_name="turn_completed", payload=_payload(user_id=""))

	assert llm.calls == []
	assert client.calls == []
