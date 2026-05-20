import json
from types import SimpleNamespace

from langchain_core.messages import ToolMessage

from context_engine.pipeline.steps.pre_llm.tool_execution import ToolExecutionStep


def test_tool_stage_summary_excludes_precondition_blocked_tools_from_executed_tools():
    tool_result = SimpleNamespace(
        tool_calls=[{"name": "document_search", "id": "call-1"}],
        tool_result_messages=[
            ToolMessage(
                content=json.dumps({
                    "success": False,
                    "error_code": "EVIDENCE_SCOPE_REQUIRED",
                }),
                tool_call_id="call-1",
                name="document_search",
            )
        ],
        execution_warnings=[],
    )
    strategy = SimpleNamespace(actual=SimpleNamespace(blocked_tools=["document_search"]))
    mcp_context = SimpleNamespace(context_strategy=strategy)

    summary = ToolExecutionStep._build_tool_stage_summary(
        SimpleNamespace(active_tools=None),
        mcp_context,
        tool_result,
    )

    assert summary["selected_tools"] == ["document_search"]
    assert summary["executed_tools"] == []
    assert summary["blocked_tools"] == ["document_search"]


def test_tool_stage_summary_recognizes_blocked_dict_tool_results():
    tool_result = SimpleNamespace(
        tool_calls=[{"name": "analysis_tool", "id": "call-1"}],
        tool_result_messages=[
            {
                "content": json.dumps({
                    "success": False,
                    "error_code": "SCOPE_REQUIRED",
                })
            }
        ],
        execution_warnings=[],
    )
    mcp_context = SimpleNamespace(context_strategy=SimpleNamespace(actual=SimpleNamespace(blocked_tools=[])))

    summary = ToolExecutionStep._build_tool_stage_summary(
        SimpleNamespace(active_tools=None),
        mcp_context,
        tool_result,
    )

    assert summary["executed_tools"] == []
    assert summary["blocked_tools"] == ["analysis_tool"]


def test_tool_stage_summary_recognizes_status_error_blocked_results():
    tool_result = SimpleNamespace(
        tool_calls=[{"name": "document_search", "id": "call-1"}],
        tool_result_messages=[
            ToolMessage(
                content=json.dumps({
                    "status": "error",
                    "error_code": "EVIDENCE_SCOPE_REQUIRED",
                }),
                tool_call_id="call-1",
                name="document_search",
            )
        ],
        execution_warnings=[],
    )
    mcp_context = SimpleNamespace(context_strategy=SimpleNamespace(actual=SimpleNamespace(blocked_tools=[])))

    summary = ToolExecutionStep._build_tool_stage_summary(
        SimpleNamespace(active_tools=None),
        mcp_context,
        tool_result,
    )

    assert summary["executed_tools"] == []
    assert summary["blocked_tools"] == ["document_search"]
