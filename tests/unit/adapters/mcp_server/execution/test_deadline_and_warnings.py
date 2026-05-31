import json
from types import SimpleNamespace

from langchain_core.messages import ToolMessage

from context_engine.adapters.mcp_server.adapter import MCPServerToolStageAdapter
from context_engine.adapters.mcp_server.execution.execution import ToolExecution
from context_engine.adapters.mcp_server.execution.invoker import ToolInvoker
from context_engine.models.execution_policy import ExecutionPolicy


def test_execution_policy_can_extend_mcp_tool_stage_deadline_for_async_workflows():
    client = MCPServerToolStageAdapter(
        transport=None,
        language_model_client=None,
        tool_loader=None,
        tool_selector=None,
        tool_executor=None,
        request_deadline_seconds=20,
    )
    policy = ExecutionPolicy.from_metadata(
        {
            "execution_policy": {
                "max_tool_calls": 5,
                "tool_stage_deadline_seconds": 200,
                "tool_execution_timeout_seconds": 45,
            }
        }
    )

    assert policy.max_tool_calls == 5
    assert policy.tool_stage_deadline_seconds == 200
    assert policy.tool_execution_timeout_seconds == 45
    assert client._deadline_seconds_for_policy(policy) == 120
    assert (
        client._deadline_seconds_for_policy(
            SimpleNamespace(tool_stage_deadline_seconds=200)
        )
        == 120
    )
    assert client._tool_execution_timeout_seconds_for_policy(policy) == 45
    assert (
        client._tool_execution_timeout_seconds_for_policy(
            SimpleNamespace(tool_execution_timeout_seconds=200)
        )
        == 120
    )
    assert client._tool_execution_timeout_seconds_for_policy(None) == 18
    assert client._deadline_seconds_for_policy(None) == 20


def test_tool_latency_warnings_align_with_gateway_budget():
    assert (
        ToolExecution._tool_latency_warnings(
            [
                ToolMessage(
                    content=json.dumps({"latency_ms": 24999}),
                    tool_call_id="call-1",
                    name="document_search",
                )
            ]
        )
        == []
    )

    warning = ToolExecution._tool_latency_warnings(
        [
            ToolMessage(
                content=json.dumps({"latency_ms": 25000}),
                tool_call_id="call-1",
                name="document_search",
            )
        ]
    )
    assert warning[0]["severity"] == "warning"

    degraded = ToolExecution._tool_latency_warnings(
        [
            ToolMessage(
                content=json.dumps({"latency_ms": 30000}),
                tool_call_id="call-1",
                name="document_search",
            )
        ]
    )
    assert degraded[0]["severity"] == "degraded"


def test_tool_latency_warnings_respect_timeout_class():
    fast_warning = ToolExecution._tool_latency_warnings(
        [
            ToolMessage(
                content=json.dumps({"latency_ms": 9000}),
                tool_call_id="call-1",
                name="fast_tool",
            )
        ],
        timeout_classes={"fast_tool": "fast"},
    )
    assert fast_warning[0]["severity"] == "warning"
    assert fast_warning[0]["timeout_class"] == "fast"

    standard_degraded = ToolExecution._tool_latency_warnings(
        [
            ToolMessage(
                content=json.dumps({"latency_ms": 25000}),
                tool_call_id="call-2",
                name="standard_tool",
            )
        ],
        timeout_classes={"standard_tool": "standard"},
    )
    assert standard_degraded[0]["severity"] == "degraded"

    slow_ok = ToolExecution._tool_latency_warnings(
        [
            ToolMessage(
                content=json.dumps({"latency_ms": 24999}),
                tool_call_id="call-3",
                name="slow_tool",
            )
        ],
        timeout_classes={"slow_tool": "slow"},
    )
    assert slow_ok == []


def test_tool_status_warnings_surface_timeout_and_skip_precondition_blocks():
    warnings = ToolExecution._tool_status_warnings(
        [
            ToolMessage(
                content=json.dumps(
                    {
                        "success": False,
                        "status": "timeout",
                        "error_code": "TOOL_EXECUTION_TIMEOUT",
                        "message": "Tool 'precedent_research' timed out after 18s",
                        "timeout_seconds": 18,
                    }
                ),
                tool_call_id="call-1",
                name="precedent_research",
            ),
            ToolMessage(
                content=json.dumps(
                    {
                        "success": False,
                        "status": "failed",
                        "error_code": "EVIDENCE_SCOPE_REQUIRED",
                    }
                ),
                tool_call_id="call-2",
                name="document_search",
            ),
        ]
    )

    assert warnings == [
        {
            "code": "TOOL_EXECUTION_TIMEOUT",
            "message": "Tool 'precedent_research' timed out after 18s",
            "stage": "tool_execution",
            "severity": "degraded",
            "tool_name": "precedent_research",
            "timeout_seconds": 18,
        }
    ]


def test_tool_invoker_failure_content_is_structured():
    payload = json.loads(
        ToolInvoker._tool_failure_content(
            tool_name="precedent_research",
            status="timeout",
            error_code="TOOL_EXECUTION_TIMEOUT",
            message="timed out",
            timeout_seconds=18.0,
        )
    )

    assert payload == {
        "success": False,
        "status": "timeout",
        "error_code": "TOOL_EXECUTION_TIMEOUT",
        "message": "timed out",
        "tool_name": "precedent_research",
        "timeout_seconds": 18.0,
    }
