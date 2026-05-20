from types import SimpleNamespace

from langchain_core.messages import AIMessage, ToolMessage

from context_engine.fusion.prompt.message_builder import DefaultMessageBuilder


class _Composer:
	def compose(self, **_kwargs):
		return "base system"


def test_document_ids_filter_adds_document_scoped_prompt_context():
	builder=DefaultMessageBuilder(prompt_composer=_Composer())
	context=SimpleNamespace(
		request=SimpleNamespace(filters={"document_ids": ["doc-1", "doc-2"]}, response_mode="auto", domain="all"),
		resources=[],
		kb_context=None,
		policy=None,
	)

	messages=builder.build_system_prefix(context)

	assert "DOCUMENT-SCOPED CONTEXT" in messages[0].content
	assert "selected document content" in messages[0].content


def test_previous_session_memory_adds_prior_context_prompt_context():
	builder=DefaultMessageBuilder(prompt_composer=_Composer())
	context=SimpleNamespace(
		request=SimpleNamespace(filters={}, response_mode="auto", domain="all"),
		resources=[],
		kb_context=None,
		policy=None,
		memory={"previous_session_context": "Prior session flagged a 90 day deadline."},
	)

	messages=builder.build_system_prefix(context)

	assert "PREVIOUS-SESSION CONTEXT" in messages[0].content
	assert "prior-session memory fact" in messages[0].content


def test_tool_selection_message_strips_internal_tool_call_fields():
	builder=DefaultMessageBuilder(prompt_composer=_Composer())
	selection=AIMessage(content="", tool_calls=[{
		"name": "document_search",
		"args": {"query": "order"},
		"id": "call-1",
	}])
	selection.tool_calls[0]["_evidence_plan_node_ids"]=["ev_1"]

	normalized=builder._normalize_tool_selection_message(
		selection,
		[ToolMessage(content="{}", tool_call_id="call-1", name="document_search")],
	)

	assert normalized.tool_calls == [{
		"name": "document_search",
		"args": {"query": "order"},
		"id": "call-1",
		"type": "tool_call",
	}]
