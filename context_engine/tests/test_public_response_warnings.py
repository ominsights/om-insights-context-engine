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
