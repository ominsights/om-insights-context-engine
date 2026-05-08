from types import SimpleNamespace

import pytest

from context_engine.client.mcp.client import MCPClient


def test_available_tools_by_identifier_accepts_name_and_slug():
	tool=SimpleNamespace(
		name="Risk Review Tool",
		metadata={"mcp_tool": {"slug": "custom_biz_risk_review_tool"}},
	)

	by_identifier=MCPClient._available_tools_by_identifier([tool])

	assert by_identifier["Risk Review Tool"] is tool
	assert by_identifier["custom_biz_risk_review_tool"] is tool


def _client_for_preparation_tests():
	client=object.__new__(MCPClient)
	client.retrieval_tool_categories=set()
	client.retrieval_tool_fallbacks=[]
	return client


def test_select_explicit_tools_accepts_name_slug_and_reports_invalid_identifier():
	client=_client_for_preparation_tests()
	tool=SimpleNamespace(
		name="Risk Review Tool",
		metadata={"mcp_tool": {"slug": "custom_biz_risk_review_tool"}},
	)

	selection_message, tool_calls, warnings=client._select_explicit_tools(
		query="review this risk",
		active_tools=["custom_biz_risk_review_tool", "Risk Review Tool", "missing_tool"],
		tools=[tool],
		business_id="biz-123",
	)

	assert selection_message is None
	assert [call["name"] for call in tool_calls] == ["Risk Review Tool"]
	assert tool_calls[0]["args"] == {"query": "review this risk"}
	assert [warning["code"] for warning in warnings] == ["INVALID_ACTIVE_TOOLS"]


def test_dedupe_identical_tool_calls_collapses_same_name_and_args():
	client=_client_for_preparation_tests()
	tool_calls=[
		{"name": "document_search", "args": {"query": "lease"}, "id": "call-1"},
		{"name": "document_search", "args": {"query": "lease"}, "id": "call-2"},
		{"name": "document_search", "args": {"query": "termination"}, "id": "call-3"},
	]

	deduped=client._dedupe_identical_tool_calls(tool_calls, business_id="biz-123")

	assert [call["id"] for call in deduped] == ["call-1", "call-3"]


def test_collapse_duplicate_read_only_calls_preserves_first_call_for_auto_selection():
	client=_client_for_preparation_tests()
	tool=SimpleNamespace(name="document_search", metadata={"mcp_tool": {"side_effect": "read"}})
	tool_calls=[
		{"name": "document_search", "args": {"query": "lease"}, "id": "call-1"},
		{"name": "document_search", "args": {"query": "termination"}, "id": "call-2"},
	]

	collapsed=client._collapse_duplicate_read_only_calls(
		tool_calls,
		tool_by_name={"document_search": tool},
		active_tools=None,
		business_id="biz-123",
	)

	assert [call["id"] for call in collapsed] == ["call-1"]


def test_prepare_tool_calls_caps_before_injecting_document_and_project_filters():
	client=_client_for_preparation_tests()
	tools=[
		SimpleNamespace(
			name="document_search",
			metadata={"mcp_tool": {
				"category": "search",
				"side_effect": "read",
				"input_schema": {"properties": {"query": {}, "document_id": {}, "project_id": {}}},
			}},
		),
		SimpleNamespace(
			name="risk_review",
			metadata={"mcp_tool": {"category": "analysis", "side_effect": "read", "input_schema": {"properties": {}}}},
		),
	]
	tool_by_name={tool.name: tool for tool in tools}
	tool_calls=[
		{"name": "document_search", "args": {"query": "lease"}, "id": "call-1"},
		{"name": "risk_review", "args": {"query": "lease"}, "id": "call-2"},
	]
	policy=SimpleNamespace(max_tool_calls=1)
	mcp_context=SimpleNamespace(context_strategy=None)

	prepared, warnings=client._prepare_tool_calls(
		query="lease",
		tool_calls=tool_calls,
		tools=tools,
		tool_by_name=tool_by_name,
		active_tools=None,
		request_filters={"document_id": "doc-123", "project_id": "project-456"},
		policy=policy,
		context_strategy=None,
		mcp_context=mcp_context,
		business_id="biz-123",
	)

	assert warnings == []
	assert len(prepared) == 1
	assert prepared[0]["name"] == "document_search"
	assert prepared[0]["args"]["document_id"] == "doc-123"
	assert prepared[0]["args"]["project_id"] == "project-456"


def test_prepare_tool_calls_does_not_inject_request_filters_into_undeclared_schema():
	client=_client_for_preparation_tests()
	tool=SimpleNamespace(
		name="generic_analysis",
		metadata={"mcp_tool": {
			"category": "analysis",
			"side_effect": "read",
			"input_schema": {"properties": {"query": {}}},
		}},
	)

	prepared, warnings=client._prepare_tool_calls(
		query="analyze this",
		tool_calls=[{"name": "generic_analysis", "args": {"query": "analyze this"}, "id": "call-1"}],
		tools=[tool],
		tool_by_name={tool.name: tool},
		active_tools=None,
		request_filters={"document_id": "doc-123", "project_id": "project-456"},
		policy=None,
		context_strategy=None,
		mcp_context=SimpleNamespace(context_strategy=None),
		business_id="biz-123",
	)

	assert warnings == []
	assert prepared[0]["args"] == {"query": "analyze this"}


def test_prepare_tool_calls_injects_uploaded_document_list_scope_for_retrieval_tool():
	client=_client_for_preparation_tests()
	tool=SimpleNamespace(
		name="document_search",
		metadata={"mcp_tool": {
			"category": "search",
			"side_effect": "read",
			"input_schema": {"properties": {"query": {}, "document_ids": {}}},
		}},
	)
	mcp_context=SimpleNamespace(
		context_strategy=None,
		request=SimpleNamespace(
			document_filenames=["General Packet.pdf", "Evidence Notes.txt", "General Packet.pdf"]
		),
		memory={},
	)

	prepared, warnings=client._prepare_tool_calls(
		query="summarize my docs",
		tool_calls=[{"name": "document_search", "args": {"query": "summarize my docs"}, "id": "call-1"}],
		tools=[tool],
		tool_by_name={"document_search": tool},
		active_tools=None,
		request_filters={},
		policy=None,
		context_strategy=None,
		mcp_context=mcp_context,
		business_id="biz-123",
	)

	assert warnings == []
	assert prepared[0]["args"]["document_ids"] == ["General Packet.pdf", "Evidence Notes.txt"]


def test_prepare_tool_calls_prefers_metadata_scoped_evidence_provider_for_multi_document_overview():
	client=_client_for_preparation_tests()
	client.retrieval_tool_categories={"search"}
	tools=[
		SimpleNamespace(
			name="evidence_finder",
			metadata={"mcp_tool": {
				"category": "search",
				"side_effect": "read",
				"provides": ["evidence_chunks"],
				"contract_role": "evidence_provider",
				"input_schema": {"properties": {"query": {}, "document_ids": {}}},
			}},
		),
		SimpleNamespace(
			name="document_analyzer",
			metadata={"mcp_tool": {
				"category": "analysis",
				"side_effect": "read",
				"requires": ["evidence_chunks"],
				"input_schema": {"properties": {"query": {}, "document_id": {}}},
			}},
		),
	]
	mcp_context=SimpleNamespace(
		context_strategy=None,
		request=SimpleNamespace(
			document_filenames=["General A.pdf", "General B.pdf", "Project Scope.txt"]
		),
		memory={},
	)

	prepared, warnings=client._prepare_tool_calls(
		query="I also have other docs can you summarize them as well",
		tool_calls=[
			{"name": "document_analyzer", "args": {"query": "summarize General A.pdf"}, "id": "call-1"},
			{"name": "document_analyzer", "args": {"query": "summarize General B.pdf"}, "id": "call-2"},
		],
		tools=tools,
		tool_by_name={tool.name: tool for tool in tools},
		active_tools=None,
		request_filters={},
		policy=None,
		context_strategy=None,
		mcp_context=mcp_context,
		business_id="biz-123",
	)

	assert warnings == []
	assert [call["name"] for call in prepared] == ["evidence_finder"]
	assert prepared[0]["args"]["query"] == "I also have other docs can you summarize them as well"
	assert prepared[0]["args"]["document_ids"] == ["General A.pdf", "General B.pdf", "Project Scope.txt"]


def test_prepare_tool_calls_does_not_inject_document_ids_into_undeclared_schema():
	client=_client_for_preparation_tests()
	client.retrieval_tool_categories={"search"}
	tool=SimpleNamespace(
		name="retrieval_without_scope",
		metadata={"mcp_tool": {
			"category": "search",
			"side_effect": "read",
			"provides": ["evidence_chunks"],
			"input_schema": {"properties": {"query": {}}},
		}},
	)
	mcp_context=SimpleNamespace(
		context_strategy=None,
		request=SimpleNamespace(document_filenames=["A.pdf", "B.pdf"]),
		memory={},
	)

	prepared, warnings=client._prepare_tool_calls(
		query="summarize these docs",
		tool_calls=[{"name": "retrieval_without_scope", "args": {"query": "summarize these docs"}, "id": "call-1"}],
		tools=[tool],
		tool_by_name={tool.name: tool},
		active_tools=None,
		request_filters={},
		policy=None,
		context_strategy=None,
		mcp_context=mcp_context,
		business_id="biz-123",
	)

	assert warnings == []
	assert "document_ids" not in prepared[0]["args"]


def test_prepare_tool_calls_injects_single_document_id_only_when_declared():
	client=_client_for_preparation_tests()
	tool=SimpleNamespace(
		name="single_doc_tool",
		metadata={"mcp_tool": {
			"category": "analysis",
			"side_effect": "read",
			"input_schema": {"properties": {"query": {}, "document_id": {}}},
		}},
	)
	mcp_context=SimpleNamespace(
		context_strategy=None,
		request=SimpleNamespace(document_filenames=["Only.pdf"]),
		memory={},
	)

	prepared, warnings=client._prepare_tool_calls(
		query="summarize this file",
		tool_calls=[{"name": "single_doc_tool", "args": {"query": "summarize this file"}, "id": "call-1"}],
		tools=[tool],
		tool_by_name={tool.name: tool},
		active_tools=None,
		request_filters={},
		policy=None,
		context_strategy=None,
		mcp_context=mcp_context,
		business_id="biz-123",
	)

	assert warnings == []
	assert prepared[0]["args"]["document_id"] == "Only.pdf"


@pytest.mark.asyncio
async def test_select_tool_calls_skips_conversational_queries_without_llm_selection():
	client=_client_for_preparation_tests()

	selection_message, tool_calls, generic_help_query, warnings=await client._select_tool_calls(
		query="Say hello in one short sentence.",
		tools=[SimpleNamespace(name="document_search")],
		mcp_context=SimpleNamespace(),
		request=SimpleNamespace(),
		business_id="biz-123",
		domain="all",
		active_tools=None,
		deadline=999999999.0,
		context_strategy=SimpleNamespace(query_type="conversational"),
	)

	assert selection_message is None
	assert tool_calls == []
	assert generic_help_query is False
	assert warnings == []


def test_auto_materialization_base_args_uses_active_document_focus():
	client=_client_for_preparation_tests()
	mcp_context=SimpleNamespace(
		request=SimpleNamespace(query="summarize payment impact", filters={}),
		memory={
			"active_focus": {
				"focus_type": "document",
				"document_filename": "02_Vendor_Services_Agreement_and_Change_Orders.docx",
			}
		},
	)

	args=client._auto_materialization_base_args(mcp_context, [])

	assert args["query"] == "summarize payment impact"
	assert args["document_id"] == "02_Vendor_Services_Agreement_and_Change_Orders.docx"


def test_auto_materialization_base_args_uses_uploaded_document_list_scope_for_provider():
	client=_client_for_preparation_tests()
	client.retrieval_tool_categories={"search"}
	provider=SimpleNamespace(
		name="document_search",
		metadata={"mcp_tool": {
			"category": "search",
			"provides": ["evidence_chunks"],
			"input_schema": {"properties": {"query": {}, "document_ids": {}}},
		}},
	)
	mcp_context=SimpleNamespace(
		request=SimpleNamespace(
			query="summarize the other docs",
			filters={},
			document_filenames=["General A.pdf", "General B.pdf"],
		),
		memory={},
	)

	args=client._auto_materialization_base_args(mcp_context, [], provider)

	assert args["query"] == "summarize the other docs"
	assert args["document_ids"] == ["General A.pdf", "General B.pdf"]


def test_retrieval_fallback_does_not_treat_generic_help_as_document_grounded():
	assert MCPClient._is_capability_help_query("hello, what can you do?")
	assert not MCPClient._looks_document_grounded_query("hello, what can you do?", "comparative")


def test_retrieval_fallback_does_not_treat_general_comparison_as_document_grounded():
	query="what is the difference between an llc and a partnership?"

	assert not MCPClient._looks_document_grounded_query(query, "comparative")


def test_retrieval_fallback_keeps_document_comparison_coverage():
	query="compare the payment terms across my uploaded contracts"

	assert MCPClient._looks_document_grounded_query(query, "comparative")


def test_draft_arg_inference_stays_domain_neutral():
	assert MCPClient._infer_draft_tool_args("draft a notice")["document_type"] == "notice"
	assert MCPClient._infer_draft_tool_args("prepare a reply")["document_type"] == "reply"
