"""Tests for prompt tool-result prioritization and truncation behavior."""

import json

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from context_engine.fusion.optimization.tool_results import (
    create_message_from_type,
    prioritize_tool_results,
    tool_result_priority,
    truncate_envelope_or_raw,
)


def _token_count(message: BaseMessage) -> int:
    return len(str(message.content))


def _truncate_message(message: BaseMessage, max_tokens: int) -> BaseMessage:
    return create_message_from_type(message, str(message.content)[:max_tokens])


def _token_counter(text: str) -> int:
    return len(text)


def _truncate_text(text: str, max_tokens: int) -> str:
    return text[:max_tokens]


def test_tool_result_priority_prefers_providers_then_category_rank():
    metadata = {
        "document_search": {"provides": ["retrieval_chunks"], "category": "lookup"},
        "draft_generator": {"category": "generation"},
        "unknown": {},
    }

    assert tool_result_priority(
        ToolMessage(content="doc", tool_call_id="1", name="document_search"), metadata
    ) == (
        0,
        3,
    )
    assert tool_result_priority(
        ToolMessage(content="draft", tool_call_id="2", name="draft_generator"), metadata
    ) == (
        1,
        2,
    )
    assert tool_result_priority(
        ToolMessage(content="other", tool_call_id="3", name="unknown"), metadata
    ) == (
        1,
        4,
    )


def test_prioritize_tool_results_keeps_original_order_after_priority_selection():
    consumer = ToolMessage(
        content="C" * 80, tool_call_id="consumer", name="draft_generator"
    )
    evidence = ToolMessage(
        content="E" * 60, tool_call_id="evidence", name="document_search"
    )
    lookup = ToolMessage(content="L" * 30, tool_call_id="lookup", name="case_lookup")
    metadata = {
        "document_search": {"provides": ["retrieval_chunks"], "category": "search"},
        "case_lookup": {"provides": ["authority"], "category": "lookup"},
        "draft_generator": {"category": "generation"},
    }

    selected, dropped = prioritize_tool_results(
        [consumer, evidence, lookup],
        100,
        count_message_tokens=_token_count,
        truncate_message=_truncate_message,
        tool_metadata_by_name=metadata,
    )

    assert [message.name for message in selected] == ["document_search", "case_lookup"]
    assert dropped == 1


def test_prioritize_tool_results_returns_original_list_when_under_budget():
    messages = [
        ToolMessage(content="short", tool_call_id="1", name="document_search"),
        ToolMessage(content="ok", tool_call_id="2", name="draft_generator"),
    ]

    selected, dropped = prioritize_tool_results(
        messages,
        100,
        count_message_tokens=_token_count,
        truncate_message=_truncate_message,
    )

    assert selected is messages
    assert dropped == 0


def test_prioritize_tool_results_truncates_one_large_high_priority_result():
    evidence = ToolMessage(
        content="E" * 180, tool_call_id="evidence", name="document_search"
    )
    consumer = ToolMessage(
        content="C" * 90, tool_call_id="consumer", name="draft_generator"
    )
    metadata = {
        "document_search": {"provides": ["retrieval_chunks"], "category": "search"}
    }

    selected, dropped = prioritize_tool_results(
        [consumer, evidence],
        120,
        count_message_tokens=_token_count,
        truncate_message=_truncate_message,
        tool_metadata_by_name=metadata,
    )

    assert [message.name for message in selected] == ["document_search"]
    assert selected[0].content == "E" * 120
    assert dropped == 2


def test_truncate_envelope_or_raw_preserves_envelope_shape_when_slim_fits():
    message = ToolMessage(
        content=json.dumps(
            {
                "tool_name": "document_search",
                "status": "success",
                "summary": "kept",
                "data": {"chunks": ["too much"]},
                "citations": [{"document_id": "doc_1"}],
            }
        ),
        tool_call_id="tool-1",
        name="document_search",
    )

    truncated = truncate_envelope_or_raw(
        message,
        200,
        token_counter=_token_counter,
        truncate_text=_truncate_text,
    )

    payload = json.loads(str(truncated.content))
    assert isinstance(truncated, ToolMessage)
    assert truncated.tool_call_id == "tool-1"
    assert truncated.name == "document_search"
    assert payload["tool_name"] == "document_search"
    assert payload["data"] is None
    assert payload["truncated"] is True
    assert payload["citations"] == [{"document_id": "doc_1"}]


def test_truncate_envelope_or_raw_truncates_summary_when_slim_is_still_too_large():
    message = ToolMessage(
        content=json.dumps(
            {
                "tool_name": "document_search",
                "status": "success",
                "summary": "S" * 100,
                "data": {"chunks": ["too much"]},
                "citations": [{"document_id": "doc_1"}],
            }
        ),
        tool_call_id="tool-1",
        name="document_search",
    )

    truncated = truncate_envelope_or_raw(
        message,
        20,
        token_counter=_token_counter,
        truncate_text=_truncate_text,
    )

    payload = json.loads(str(truncated.content))
    assert payload["data"] is None
    assert payload["truncated"] is True
    assert payload["summary"] == "S" * 10


def test_truncate_envelope_or_raw_handles_raw_or_invalid_json_content():
    message = ToolMessage(
        content="{not json", tool_call_id="tool-1", name="document_search"
    )

    truncated = truncate_envelope_or_raw(
        message,
        4,
        token_counter=_token_counter,
        truncate_text=_truncate_text,
    )

    assert isinstance(truncated, ToolMessage)
    assert truncated.content == "{not"
    assert truncated.tool_call_id == "tool-1"


def test_create_message_from_type_preserves_supported_message_families():
    ai = AIMessage(
        content="old",
        additional_kwargs={"role": "assistant"},
        response_metadata={"model": "test"},
    )

    assert create_message_from_type(HumanMessage(content="old"), "new").content == "new"
    assert (
        create_message_from_type(SystemMessage(content="old"), "new").content == "new"
    )

    rebuilt_ai = create_message_from_type(ai, "new")
    assert isinstance(rebuilt_ai, AIMessage)
    assert rebuilt_ai.content == "new"
    assert rebuilt_ai.additional_kwargs == {"role": "assistant"}
    assert rebuilt_ai.response_metadata == {"model": "test"}

    rebuilt_fallback = create_message_from_type(
        BaseMessage(content="old", type="custom"), "new"
    )
    assert isinstance(rebuilt_fallback, AIMessage)
    assert rebuilt_fallback.content == "new"
