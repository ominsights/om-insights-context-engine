from types import SimpleNamespace

import pytest

from context_engine.cache.core.cache_scope import CacheScope
from context_engine.cache.dedup.cache_interceptor import CacheInterceptor
from context_engine.cache.session.session_semantic_cache import SessionSemanticCache
from context_engine.cache.tool.mcp_tool_cache import MCPToolCache
from context_engine.models.context_strategy import ContextStrategyTrace
from context_engine.models.grounding import GroundingAction, GroundingGuardResult, GroundingMode
from context_engine.models.mcp_response import CEResponseData
from context_engine.models.phase_results import LLMResult, PreLLMResult
from context_engine.models.request import Request
from context_engine.phases.post_llm.default_post_llm_phase import DefaultPostLLMPhase


def _request(**overrides):
	data={
		"request_id": "req-1",
		"business_id": "biz-1",
		"user_id": "user-1",
		"session_id": "sess-1",
		"query": "Find the payment clause",
	}
	data.update(overrides)
	return Request(**data)


def test_cache_scope_changes_with_filters_and_model_policy():
	base=CacheScope.from_request(_request(filters={"project_id": "project-a"}))
	other_project=CacheScope.from_request(_request(filters={"project_id": "project-b"}))
	strong=CacheScope.from_request(_request(
		filters={"project_id": "project-a"},
		metadata={"execution_policy": {"llm_tier": "strong"}},
	))
	other_user=CacheScope.from_request(_request(filters={"project_id": "project-a"}, user_id="user-2"))

	assert base.scope_key != other_project.scope_key
	assert base.scope_key != strong.scope_key
	assert base.scope_key != other_user.scope_key


def test_tool_semantic_cache_scope_includes_project_id():
	cache=object.__new__(MCPToolCache)
	cache.cache_prefix="tool_cache"

	project_a=cache._build_meta_key("document_search", {
		"query": "payment clause",
		"document_id": "doc-1",
		"project_id": "project-a",
	}, "biz-1")
	project_b=cache._build_meta_key("document_search", {
		"query": "payment clause",
		"document_id": "doc-1",
		"project_id": "project-b",
	}, "biz-1")

	assert project_a != project_b


def test_tool_semantic_cache_scope_includes_user_id():
	cache=object.__new__(MCPToolCache)
	cache.cache_prefix="tool_cache"

	user_a=cache._build_meta_key("document_search", {
		"query": "payment clause",
		"document_id": "doc-1",
	}, "biz-1", user_id="user-1")
	user_b=cache._build_meta_key("document_search", {
		"query": "payment clause",
		"document_id": "doc-1",
	}, "biz-1", user_id="user-2")

	assert user_a != user_b
	assert "user-1" not in user_a


def test_session_semantic_cache_meta_key_includes_response_signature():
	cache=object.__new__(SessionSemanticCache)
	cache.cache_prefix="cache:session"
	project_a=CacheScope.from_request(_request(filters={"project_id": "project-a"}))
	project_b=CacheScope.from_request(_request(filters={"project_id": "project-b"}))

	project_a_key=cache._build_meta_key(project_a)
	project_b_key=cache._build_meta_key(project_b)

	assert project_a_key != project_b_key
	assert project_a.response_signature.key_suffix in project_a_key


class _Hook:
	def __init__(self):
		self.events=[]

	async def handle(self, *, event_name, payload):
		self.events.append((event_name, payload))


class _Persistence:
	def __init__(self):
		self.calls=0

	async def persist_turn_async(self, **_kwargs):
		self.calls+=1
		return {}


class _Tracker:
	def __init__(self):
		self.context=SimpleNamespace(trace_id="trace-1", stage_metadata={})
		self.stages=[]

	def start_stage(self, stage):
		self.stages.append(("start", stage))

	def end_stage(self, stage, status="complete", metadata=None):
		self.stages.append(("end", stage, status, metadata or {}))


@pytest.mark.asyncio
async def test_post_llm_hooks_run_without_session_id_without_persistence():
	hook=_Hook()
	persistence=_Persistence()
	phase=DefaultPostLLMPhase(
		persistence_coordinator=persistence,
		post_turn_hooks=[hook],
		post_turn_hook_timeout_seconds=1.0,
	)
	request=_request(session_id=None)
	pre_llm=PreLLMResult(
		final_messages=[],
		mcp_context=SimpleNamespace(
			response_mode="auto",
			context_strategy=ContextStrategyTrace(),
			_tool_stage_summary={},
		),
		langchain_memory=None,
	)

	await phase.execute(request, LLMResult(response_text="Answer"), pre_llm, _Tracker())
	tasks=list(phase._inflight_tasks)
	await asyncio_gather(tasks)

	assert persistence.calls == 0
	assert hook.events
	assert hook.events[0][0] == "turn_completed"
	assert hook.events[0][1]["session_id"] is None


@pytest.mark.asyncio
async def test_cache_hit_hook_uses_lightweight_event():
	hook=_Hook()
	interceptor=CacheInterceptor(service=object(), enabled=False, post_turn_hooks=[hook])
	request=_request()
	response=CEResponseData(
		request_id=request.request_id,
		trace_id="trace-1",
		response="Cached answer",
		response_mode="auto",
		context_strategy=ContextStrategyTrace().to_response_dict(),
	)
	payload=interceptor._build_cache_hit_hook_payload(
		request=request,
		trace_id="trace-1",
		tier="exact",
		cached={"tool_results": [{"content": "evidence"}]},
		response=response,
	)

	await interceptor._run_cache_hit_hooks(payload=payload)

	assert hook.events
	assert hook.events[0][0] == "cache_hit_served"
	assert hook.events[0][1]["cache_tier"] == "exact"


def test_post_llm_hook_payload_includes_tool_results_and_full_guard_result():
	phase=DefaultPostLLMPhase(persistence_coordinator=_Persistence())
	request=_request()
	strategy=ContextStrategyTrace(is_document_scoped=True)
	guard_result=GroundingGuardResult(
		grounding_mode=GroundingMode.DOCUMENT_GROUNDED,
		grounding_passed=True,
		grounding_action=GroundingAction.PASS,
		grounding_reason="document_grounded_evidence_present",
		observed_checks={"zero_evidence": {"usable_evidence_count": 1}},
	)
	pre_llm=PreLLMResult(
		final_messages=[],
		mcp_context=SimpleNamespace(
			response_mode="auto",
			context_strategy=strategy,
			_tool_stage_summary={"selected_tools": ["document_search"]},
			tool_results=[{
				"tool_name": "document_search",
				"content": "Evidence content",
				"tool_call_id": "call-1",
			}],
			grounding_guard_result=guard_result.model_dump(mode="json"),
		),
		langchain_memory=None,
	)

	payload=phase._build_post_turn_hook_payload(
		request=request,
		llm_result=LLMResult(response_text="Answer"),
		pre_llm_result=pre_llm,
		tracker=_Tracker(),
	)

	assert payload["tool_result_count"] == 1
	assert payload["tool_results"][0]["tool_name"] == "document_search"
	assert payload["grounding_guard_result"]["observed_checks"]["zero_evidence"]["usable_evidence_count"] == 1


async def asyncio_gather(tasks):
	if tasks:
		import asyncio
		await asyncio.gather(*tasks)
