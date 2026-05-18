from types import SimpleNamespace

from context_engine.models.execution_warning import ExecutionWarning
from context_engine.models.request import Request
from context_engine.pipeline.orchestrator import ContextEnginePipelineOrchestrator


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

	response=ContextEnginePipelineOrchestrator._build_public_response(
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
