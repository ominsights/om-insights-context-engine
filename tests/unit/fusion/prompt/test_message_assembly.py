"""Tests for provider-safe final prompt message assembly."""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from context_engine.fusion.prompt.message_builder import DefaultMessageBuilder


class _Composer:
    def compose(self, **_kwargs):
        return "base system"

    def get_tool_result_frame(self):
        return "Tool results are provided below."


def test_assemble_final_keeps_variable_context_before_history_and_tool_adjacency():
    builder = DefaultMessageBuilder(prompt_composer=_Composer())
    tool_result = ToolMessage(
        content="{}", tool_call_id="call-1", name="document_search"
    )
    messages = builder.assemble_final(
        system_prefix=[SystemMessage(content="stable prompt")],
        chat_history=[HumanMessage(content="earlier question")],
        current_user_turn=HumanMessage(content="current question"),
        tool_selection_message=AIMessage(
            content="selected",
            tool_calls=[{"name": "other_tool", "args": {"x": 1}, "id": "call-other"}],
        ),
        tool_result_messages=[tool_result],
        summary_memory="prior summary",
        variable_context_blocks=["record context"],
    )

    assert [type(message).__name__ for message in messages] == [
        "SystemMessage",
        "SystemMessage",
        "HumanMessage",
        "HumanMessage",
        "AIMessage",
        "ToolMessage",
    ]
    assert messages[0].content == "stable prompt"
    assert "REFERENCE MATERIALS:\nrecord context" in messages[1].content
    assert "Conversation Summary: prior summary" in messages[1].content
    assert "Tool results are provided below." in messages[1].content
    assert messages[-2].tool_calls == [
        {
            "name": "document_search",
            "args": {},
            "id": "call-1",
            "type": "tool_call",
        }
    ]
    assert messages[-1] is tool_result


def test_assemble_final_drops_tool_selection_message_without_tool_results():
    builder = DefaultMessageBuilder(prompt_composer=_Composer())

    messages = builder.assemble_final(
        system_prefix=[SystemMessage(content="stable prompt")],
        chat_history=[],
        current_user_turn=HumanMessage(content="current question"),
        tool_selection_message=AIMessage(
            content="selected",
            tool_calls=[{"name": "document_search", "args": {}, "id": "call-1"}],
        ),
        tool_result_messages=[],
        summary_memory="",
        variable_context_blocks=[],
    )

    assert [type(message).__name__ for message in messages] == [
        "SystemMessage",
        "HumanMessage",
    ]
    assert all(not isinstance(message, AIMessage) for message in messages)
