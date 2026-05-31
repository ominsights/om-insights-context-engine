"""Behavioral coverage for SmartContextManager before responsibility splits."""

import pytest
from langchain_core.messages import HumanMessage, ToolMessage

from context_engine.fusion.optimization.smart_context_manager import SmartContextManager


def _word_tokens(text: str) -> int:
	return len(str(text or "").split())


@pytest.mark.asyncio
async def test_smart_context_manager_prioritizes_evidence_tool_results_within_budget():
	manager = SmartContextManager(max_tokens=34, token_counter=_word_tokens, recent_message_count=2)
	consumer = ToolMessage(
		content="consumer synthesis " + " ".join(["detail"] * 260),
		tool_call_id="call-consumer",
		name="analysis_tool",
	)
	evidence = ToolMessage(
		content="primary evidence " + " ".join(["clause"] * 145),
		tool_call_id="call-evidence",
		name="document_search",
	)

	optimized = await manager.optimize_context(
		query="summarize the evidence",
		chat_history=[],
		summaries=None,
		tool_results=[consumer, evidence],
		resources=[],
		tool_metadata_by_name={
			"document_search": {"provides": ["evidence_chunks"], "category": "search"},
			"analysis_tool": {"category": "analysis"},
		},
	)

	assert [message.name for message in optimized.selected_tool_results] == ["document_search"]
	assert optimized.dropped_elements["tool_results"] == 1
	assert optimized.token_breakdown["tool_results"] > 0


@pytest.mark.asyncio
async def test_smart_context_manager_uses_planner_history_window_before_heuristic_default():
	manager = SmartContextManager(max_tokens=200, token_counter=_word_tokens, recent_message_count=4)
	history = [HumanMessage(content=f"message {index}") for index in range(10)]

	optimized = await manager.optimize_context(
		query="summarize tax filing requirements",
		chat_history=history,
		summaries=None,
		tool_results=[],
		resources=[],
		context_strategy=type("Plan", (), {"query_type": "factual"})(),
	)

	assert len(optimized.selected_messages) == 6
	assert optimized.dropped_elements["messages"] == 4


@pytest.mark.asyncio
async def test_smart_context_manager_truncates_summary_within_adaptive_summary_budget():
	manager = SmartContextManager(max_tokens=1000, token_counter=_word_tokens, recent_message_count=2)
	summary = " ".join(["summary"] * 300)

	optimized = await manager.optimize_context(
		query="fresh question",
		chat_history=[],
		summaries=summary,
		tool_results=[],
		resources=[],
	)

	assert optimized.selected_summaries is not None
	assert optimized.selected_summaries.endswith("...")
	assert optimized.dropped_elements["summary_truncated"] is True
	assert optimized.token_breakdown["summary"] <= 200


@pytest.mark.asyncio
async def test_smart_context_manager_uses_configured_summary_budget_floor_for_long_sessions():
	manager = SmartContextManager(
		max_tokens=1000,
		token_counter=_word_tokens,
		recent_message_count=2,
		summary_budget_floor_tokens=350,
	)
	summary = " ".join(["summary"] * 300)

	optimized = await manager.optimize_context(
		query="fresh question",
		chat_history=[],
		summaries=summary,
		tool_results=[],
		resources=[],
	)

	assert optimized.selected_summaries == summary
	assert optimized.dropped_elements["summary_truncated"] is False
	assert optimized.token_breakdown["summary"] == 300
