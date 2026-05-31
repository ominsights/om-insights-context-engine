import asyncio

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from context_engine.adapters.mcp_server.selection import selector as selector_module
from context_engine.adapters.mcp_server.selection.selector import LLMToolSelector


class _FakeTool:
    name = "document_search"


class _RecordingModel:
    def __init__(self, response=None, error=None, delay=0.0):
        self.response = response or AIMessage(
            content="selected",
            tool_calls=[
                {
                    "name": "document_search",
                    "args": {"query": "payment terms"},
                    "id": "call-1",
                }
            ],
        )
        self.error = error
        self.delay = delay
        self.bound_tools = None
        self.calls = []

    def bind_tools(self, tools):
        self.bound_tools = list(tools)
        return self

    async def ainvoke(self, messages, config=None):
        self.calls.append((messages, config))
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return self.response


def test_llm_tool_selector_merge_metadata_preserves_existing_config():
    merged = LLMToolSelector._merge_metadata(
        {"metadata": {"existing": "kept"}, "tags": ["ce"]},
        request_id="req-1",
        business_id="biz-1",
        session_id=None,
    )

    assert merged == {
        "metadata": {"existing": "kept", "request_id": "req-1", "business_id": "biz-1"},
        "tags": ["ce"],
    }


def test_llm_tool_selector_builds_scope_aware_prompt_without_raw_ids():
    selector = LLMToolSelector(_RecordingModel(), max_history_messages=2)
    messages = selector._build_messages(
        "What are the payment terms?",
        conversation_history=[
            HumanMessage(content="old"),
            object(),
            HumanMessage(content="recent one"),
            HumanMessage(content="recent two"),
        ],
        conversation_summary="Earlier we discussed the vendor agreement.",
        business_id="biz-123",
        domain="legal",
        document_filenames=[f"doc-{index}.pdf" for index in range(20)],
        tool_selection_hint={
            "query_type": "factual",
            "layout_hint": "document_grounded",
            "preferred_categories": ["retrieval", "search"],
            "needs_cross_session": True,
            "evidence_scope": {
                "has_scope": True,
                "scope_fields": ["document_ids", "project_id"],
                "document_count": 2,
                "has_project_scope": True,
            },
        },
    )

    assert isinstance(messages[0], SystemMessage)
    system_text = messages[0].content
    assert "Business: biz-123" in system_text
    assert "Domain: legal" in system_text
    assert "doc-14.pdf" in system_text
    assert "doc-15.pdf" not in system_text
    assert (
        "Trusted evidence scope present: fields=document_ids, project_id" in system_text
    )
    assert "Preferred generic tool categories: retrieval, search" in system_text
    assert isinstance(messages[1], SystemMessage)
    assert "Earlier we discussed" in messages[1].content
    assert [message.content for message in messages[-3:]] == [
        "recent one",
        "recent two",
        "What are the payment terms?",
    ]


@pytest.mark.asyncio
async def test_llm_tool_selector_invokes_bound_model_with_metadata_and_returns_tool_calls():
    model = _RecordingModel()
    selector = LLMToolSelector(model)
    tools = [_FakeTool()]

    result = await selector.select_tool(
        "Find payment terms",
        tools,
        config={"metadata": {"existing": "kept"}},
        request_id="req-1",
        business_id="biz-1",
        session_id="session-1",
        conversation_id="conversation-1",
        domain="legal",
        document_filenames=["Agreement.pdf"],
        tool_selection_hint={"query_type": "factual"},
    )

    assert model.bound_tools == tools
    assert result["tool_calls"][0]["name"] == "document_search"
    assert result["tool_calls"][0]["args"] == {"query": "payment terms"}
    assert result["tool_calls"][0]["id"] == "call-1"
    messages, config = model.calls[0]
    assert messages[-1].content == "Find payment terms"
    assert config["metadata"]["existing"] == "kept"
    assert config["metadata"]["request_id"] == "req-1"
    assert config["metadata"]["business_id"] == "biz-1"
    assert config["metadata"]["session_id"] == "session-1"
    assert config["metadata"]["conversation_id"] == "conversation-1"


@pytest.mark.asyncio
async def test_llm_tool_selector_timeout_returns_typed_debug_error(monkeypatch):
    monkeypatch.setattr(selector_module, "TOOL_SELECTION_TIMEOUT", 0.01)
    selector = LLMToolSelector(_RecordingModel(delay=0.1))

    result = await selector.select_tool("Find documents", [_FakeTool()])

    assert result["selection_message"] is None
    assert result["tool_calls"] == []
    assert result["debug_error"] == "Tool selection timed out after 0.01s"


@pytest.mark.asyncio
async def test_llm_tool_selector_exception_returns_typed_debug_error():
    selector = LLMToolSelector(_RecordingModel(error=RuntimeError("model down")))

    result = await selector.select_tool("Find documents", [_FakeTool()])

    assert result["selection_message"] is None
    assert result["tool_calls"] == []
    assert result["debug_error"] == "RuntimeError: model down"
