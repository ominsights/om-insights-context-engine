from types import SimpleNamespace

from langchain_core.messages import AIMessage, ToolMessage

from context_engine.fusion.prompt.message_builder import DefaultMessageBuilder
from context_engine.fusion.prompt.prompt_builder import PromptBuilder


class _Composer:
	def compose(self, **_kwargs):
		return "base system"


def test_document_ids_filter_adds_document_scoped_prompt_context():
	builder=DefaultMessageBuilder(prompt_composer=_Composer())
	context=SimpleNamespace(
		request=SimpleNamespace(
			filters={"document_ids": ["doc-1", "doc-2"]},
			metadata={"scope_mode": "document"},
			response_mode="auto",
			domain="all",
		),
		resources=[],
		kb_context=None,
		policy=None,
	)

	messages=builder.build_system_prefix(context)

	assert "DOCUMENT-SCOPED CONTEXT" in messages[0].content
	assert "selected document content" in messages[0].content


def test_record_scope_with_linked_document_ids_does_not_add_document_chat_instruction():
	builder=DefaultMessageBuilder(prompt_composer=_Composer())
	context=SimpleNamespace(
		request=SimpleNamespace(
			filters={"document_ids": ["doc-1", "doc-2"]},
			metadata={"scope_mode": "record"},
			response_mode="auto",
			domain="all",
			record_context={
				"source_blocks": [{
					"source_type": "record_details",
					"label": "Record details",
					"content": "Parties:\n1. Alpha\n2. Beta",
					"count": 1,
				}]
			},
		),
		resources=[],
		kb_context=None,
		policy=None,
		memory={},
	)

	messages=builder.build_system_prefix(context)

	assert "RECORD-SCOPED CONTEXT" in messages[0].content
	assert "DOCUMENT-SCOPED CONTEXT" not in messages[0].content
	assert "check the selected record context first" in messages[0].content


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


def test_record_context_adds_generic_record_scoped_instruction():
	builder=DefaultMessageBuilder(prompt_composer=_Composer())
	context=SimpleNamespace(
		request=SimpleNamespace(
			filters={"document_ids": []},
			response_mode="auto",
			domain="all",
			record_context={
				"source_blocks": [{
					"source_type": "record_details",
					"label": "Matter details",
					"content": "Respondents:\n1. Alpha\n2. Beta",
					"count": 1,
				}]
			},
		),
		resources=[],
		kb_context=None,
		policy=None,
		memory={},
	)

	messages=builder.build_system_prefix(context)

	assert "RECORD-SCOPED CONTEXT" in messages[0].content
	assert "selected record sources" in messages[0].content
	assert "Beta" not in messages[0].content


def test_record_context_source_blocks_are_budgeted_variable_resources():
	prompt_builder=PromptBuilder(message_builder=DefaultMessageBuilder(prompt_composer=_Composer()))
	context=SimpleNamespace(
		request=SimpleNamespace(
			record_context={
				"source_blocks": [{
					"source_type": "record_details",
					"label": "Matter details",
					"content": "Respondents:\n1. Alpha\n2. Beta",
					"count": 1,
				}]
			},
		),
		memory={},
		resources=[],
	)

	resources=prompt_builder._build_variable_context_resources(context)

	assert resources == [{
		"name": "Matter details",
		"content": "Respondents:\n1. Alpha\n2. Beta",
		"source_kind": "record_context",
		"record_source_type": "record_details",
	}]


def test_record_summary_source_block_is_budgeted_variable_resource():
	prompt_builder=PromptBuilder(message_builder=DefaultMessageBuilder(prompt_composer=_Composer()))
	context=SimpleNamespace(
		request=SimpleNamespace(
			record_context={
				"source_blocks": [{
					"source_type": "record_summary",
					"label": "Latest intelligence brief",
					"content": "AI-generated summary orientation.",
					"count": 1,
				}]
			},
		),
		memory={},
		resources=[],
	)

	resources=prompt_builder._build_variable_context_resources(context)

	assert resources == [{
		"name": "Latest intelligence brief",
		"content": "AI-generated summary orientation.",
		"source_kind": "record_context",
		"record_source_type": "record_summary",
	}]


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
