from types import SimpleNamespace

import pytest
from langchain_core.messages import HumanMessage

from context_engine.models.context_strategy import ContextStrategyTrace
from context_engine.models.execution_policy import ExecutionPolicy
from context_engine.phases.llm.default_llm_phase import DefaultLLMPhase
from context_engine.phases.llm.model_selector import DefaultModelSelector


class _FakeModel:
	def __init__(self, name):
		self.name=name
		self.bound={}

	def bind(self, **kwargs):
		clone=_FakeModel(self.name)
		clone.bound=dict(kwargs)
		return clone

	def invoke(self, _messages, config=None):
		return SimpleNamespace(
			content=f"{self.name}:{self.bound.get('max_tokens', 'default')}",
			usage_metadata={"input_tokens": 1, "output_tokens": 2, "total_tokens": 3},
		)


class _Tracker:
	def __init__(self):
		self.metadata={}

	def start_stage(self, _stage):
		pass

	def end_stage(self, stage, status="complete", metadata=None):
		self.metadata[stage]=metadata or {}

	def record_metric(self, key, value):
		self.metadata[key]=value


@pytest.mark.asyncio
async def test_llm_phase_routes_by_policy_and_records_selection():
	selector=DefaultModelSelector(
		default_model=_FakeModel("standard"),
		fast_model=_FakeModel("fast"),
		strong_model=_FakeModel("strong"),
		default_timeout_seconds=45,
		tier_timeouts={"fast": 10, "standard": 45, "strong": 60},
		model_labels={"fast": "gpt-fast", "standard": "gpt-standard", "strong": "gpt-strong"},
	)
	phase=DefaultLLMPhase(llm_model=_FakeModel("standard"), timeout_seconds=45, model_selector=selector)
	strategy=ContextStrategyTrace()
	context=SimpleNamespace(
		policy=ExecutionPolicy(llm_tier="fast", max_response_tokens=321),
		context_strategy=strategy,
		langchain_config=None,
	)
	tracker=_Tracker()

	result=await phase.execute([HumanMessage(content="hello")], context, tracker)

	assert result.response_text == "fast:321"
	assert strategy.actual.llm_tier == "fast"
	assert strategy.actual.llm_model_label == "gpt-fast"
	assert strategy.actual.llm_timeout_seconds == 10
	assert tracker.metadata["llm_invocation"]["llm_model_label"] == "gpt-fast"

