"""Tests for prompt evidence previews near the user turn."""

import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from context_engine.fusion.prompt.message_builder import DefaultMessageBuilder
from context_engine.fusion.prompt.prompt_builder import PromptBuilder


class _Composer:
    def compose(self, **_kwargs):
        return "base system"

    def get_tool_result_frame(self):
        return "Tool results are provided below."


def test_prompt_builder_evidence_brief_summarizes_json_payload():
    prompt_builder = PromptBuilder(
        message_builder=DefaultMessageBuilder(prompt_composer=_Composer())
    )
    tool_message = ToolMessage(
        content=json.dumps(
            {
                "summary": "Clause 4 requires notice before termination.",
                "data": {"raw_chunks": [{"text": "one"}, {"text": "two"}]},
                "citations": [{"filename": "msa.pdf", "page": 7}],
            }
        ),
        tool_call_id="call-1",
        name="document_search",
    )

    brief = prompt_builder._build_evidence_brief(
        [tool_message],
        {"document_search": {"category": "search"}},
        record_context_first=True,
    )

    assert "- document_search (search): 2 result(s) | sources: msa.pdf p.7" in brief
    assert "Clause 4 requires notice before termination." in brief
    assert "check the record context in REFERENCE MATERIALS first" in brief


def test_prompt_builder_evidence_brief_uses_nested_citations_and_plain_text():
    prompt_builder = PromptBuilder(
        message_builder=DefaultMessageBuilder(prompt_composer=_Composer())
    )
    json_tool = ToolMessage(
        content=json.dumps(
            {
                "summary": "Nested source summary",
                "data": {
                    "results": [{"text": "one"}],
                    "citations": [{"document_name": "award.pdf"}],
                },
            }
        ),
        tool_call_id="call-1",
        name="case_lookup",
    )
    plain_tool = ToolMessage(
        content="Plain tool evidence\nwith newline.",
        tool_call_id="call-2",
        name="plain_tool",
    )

    brief = prompt_builder._build_evidence_brief([json_tool, plain_tool])

    assert (
        "case_lookup: 1 result(s) | sources: award.pdf | Nested source summary" in brief
    )
    assert "plain_tool: Plain tool evidence with newline." in brief
    assert "primary basis for your answer" in brief


@pytest.mark.asyncio
async def test_prompt_builder_synthesize_appends_evidence_brief_and_variable_context():
    prompt_builder = PromptBuilder(
        message_builder=DefaultMessageBuilder(prompt_composer=_Composer())
    )
    context = SimpleNamespace(
        request=SimpleNamespace(
            query="What is the notice period?",
            filters={},
            metadata={},
            response_mode="auto",
            domain="all",
            record_context={
                "source_blocks": [
                    {
                        "source_type": "record_details",
                        "label": "Record details",
                        "content": "Party: Alpha",
                        "count": 1,
                    }
                ]
            },
        ),
        resources=[
            {"name": "business_description", "content": "stable"},
            {"name": "workspace_note", "content": "variable resource"},
            {"name": "empty_note", "content": ""},
        ],
        memory={"previous_session_context": "Prior session flagged notice risk."},
        kb_context=None,
        policy=None,
        context_strategy=None,
    )
    tool_message = ToolMessage(
        content=json.dumps(
            {
                "tool_name": "document_search",
                "status": "success",
                "summary": "Found notice period evidence.",
                "data": {"raw_chunks": [{"text": "90 days", "filename": "msa.pdf"}]},
            }
        ),
        tool_call_id="call-1",
        name="document_search",
    )

    messages = await prompt_builder.synthesize(
        context,
        chat_history=[],
        selection_message=AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "document_search",
                    "args": {},
                    "id": "call-1",
                }
            ],
        ),
        tool_result_messages=[tool_message],
        summary_memory="Conversation summary",
        tool_metadata_by_name={"document_search": {"category": "search"}},
    )

    assert messages[0].content.startswith("base system")
    assert "RECORD-SCOPED CONTEXT" in messages[0].content
    assert "PREVIOUS-SESSION CONTEXT" in messages[0].content
    assert "RECORD_CONTEXT: Record Details\nParty: Alpha" in messages[1].content
    assert (
        "MEMORY: Previous Session Context\nPrior session flagged notice risk."
        in messages[1].content
    )
    assert "RESOURCE: Workspace Note\nvariable resource" in messages[1].content
    assert "Conversation Summary: Conversation summary" in messages[1].content
    assert "Retrieved evidence preview" in messages[2].content
    assert "document_search (search)" in messages[2].content
    assert isinstance(messages[-2], AIMessage)
    assert isinstance(messages[-1], ToolMessage)
