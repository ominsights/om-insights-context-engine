from types import SimpleNamespace

from langchain_core.messages import ToolMessage

from context_engine.models.execution_warning import ExecutionWarning
from context_engine.models.request import Request
from context_engine.pipeline.response_builder import build_public_response


def test_public_response_filters_info_only_execution_warnings():
	request=Request(
		request_id="req-123",
		business_id="biz-123",
		query="Say hello",
	)
	tracker=SimpleNamespace(
		context=SimpleNamespace(stage_metadata={}, trace_id="trace-123"),
		warnings=[
			ExecutionWarning(
				code="AUTO_MATERIALIZATION_APPLIED",
				message="Internal orchestration detail",
				stage="tool_execution",
				severity="info",
			),
			ExecutionWarning(
				code="TOOL_EXECUTION_FAILED",
				message="Tool failed",
				stage="tool_execution",
				severity="warning",
			),
		],
	)

	response=build_public_response(
		request=request,
		tracker=tracker,
		response_text="Hello!",
		response_mode="auto",
		context_strategy={},
		debug_logs=[],
		tool_results=[],
		combined_token_usage={},
	)

	assert [warning["code"] for warning in response.execution_warnings] == ["TOOL_EXECUTION_FAILED"]


def test_public_response_excludes_context_blocked_tools_from_tools_used():
	request=Request(
		request_id="req-123",
		business_id="biz-123",
		query="Find the clause",
	)
	tracker=SimpleNamespace(
		context=SimpleNamespace(stage_metadata={}, trace_id="trace-123"),
		warnings=[],
	)

	response=build_public_response(
		request=request,
		tracker=tracker,
		response_text="Please select a document.",
		response_mode="auto",
		context_strategy={"actual": {"blocked_tools": ["document_search"]}},
		debug_logs=[],
		tool_results=[
			ToolMessage(
				name="document_search",
				tool_call_id="call-1",
				content='{"status": "error", "error_code": "EVIDENCE_SCOPE_REQUIRED"}',
			)
		],
		combined_token_usage={},
		preferred_tools=["document_search"],
	)

	assert response.tools_used == []


def test_public_response_marks_model_only_answer_basis_for_general_scope():
	request=Request(
		request_id="req-123",
		business_id="biz-123",
		query="What is limitation?",
		metadata={"scope_mode": "general"},
	)
	tracker=SimpleNamespace(context=SimpleNamespace(stage_metadata={}, trace_id="trace-123"), warnings=[])
	context_strategy={"actual": {"scope_mode": "general"}}

	response=build_public_response(
		request=request,
		tracker=tracker,
		response_text="A limitation period is...",
		response_mode="auto",
		context_strategy=context_strategy,
		debug_logs=[],
		tool_results=[],
		combined_token_usage={},
	)

	assert response.context_strategy["actual"]["answer_basis"] == "model"


def test_public_response_marks_workspace_document_answer_basis_when_sources_exist():
	request=Request(
		request_id="req-123",
		business_id="biz-123",
		query="Search workspace docs",
		metadata={"scope_mode": "workspace_search"},
	)
	tracker=SimpleNamespace(context=SimpleNamespace(stage_metadata={}, trace_id="trace-123"), warnings=[])
	context_strategy={"actual": {"scope_mode": "workspace_search"}}

	response=build_public_response(
		request=request,
		tracker=tracker,
		response_text="Found it.",
		response_mode="auto",
		context_strategy=context_strategy,
		debug_logs=[],
		tool_results=[
			ToolMessage(
				name="document_search",
				tool_call_id="call-1",
				content='{"success": true, "sources": [{"kind": "document", "source_id": "doc-1", "label": "Doc.pdf", "tool": "document_search"}]}',
			)
		],
		combined_token_usage={},
	)

	assert response.context_strategy["actual"]["answer_basis"] == "workspace_documents"
