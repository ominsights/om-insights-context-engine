"""Pre-LLM MCP tool execution step."""

import json
from typing import Any

from context_engine.adapters.mcp_server.protocols import ToolExecutorProtocol
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.protocols import PipelineStepProtocol, StepContract


class ToolExecutionStep(PipelineStepProtocol):
    """Execute MCP tools and attach stable tool-stage facts."""

    name = "tool_execution"
    contract = StepContract(
        name=name,
        requires=frozenset({"request", "tracker", "mcp_context"}),
        provides=frozenset({"tool_result", "mcp_context"}),
        stage_name="tool_execution",
    )

    def __init__(self, tool_executor: ToolExecutorProtocol):
        self.tool_executor = tool_executor

    def should_run(self, context: PipelineContext) -> bool:
        return True

    async def execute(self, context: PipelineContext) -> PipelineContext:
        tracker = context.tracker
        tracker.start_stage("tool_execution")

        tool_result = await self.tool_executor.run_tools_async(context.mcp_context)

        for warning in getattr(tool_result, "execution_warnings", []):
            tracker.add_warning(
                warning.get("code", "TOOL_WARNING"),
                warning.get("message", ""),
                warning.get("stage", "tool_execution"),
                warning.get("severity", "warning"),
            )

        tracker.end_stage(
            "tool_execution",
            metadata={
                "tool_calls_count": len(tool_result.tool_calls)
                if tool_result.tool_calls
                else 0,
                "has_selection_message": tool_result.selection_message is not None,
                "tool_result_count": len(tool_result.tool_result_messages)
                if tool_result.tool_result_messages
                else 0,
            },
        )

        context.tool_result = tool_result
        context.mcp_context.tool_results = list(
            getattr(tool_result, "tool_result_messages", None) or []
        )
        context.mcp_context.tool_metadata_by_name = (
            getattr(tool_result, "tool_metadata_by_name", {}) or {}
        )
        if getattr(context.mcp_context, "context_strategy", None):
            context.mcp_context.context_strategy.mark_actual(
                tool_calls_count=len(tool_result.tool_calls)
                if tool_result.tool_calls
                else 0,
                tool_result_count=len(tool_result.tool_result_messages)
                if tool_result.tool_result_messages
                else 0,
                tools_skipped=not bool(
                    tool_result.tool_calls or tool_result.tool_result_messages
                ),
            )
        context.mcp_context._tool_stage_summary = self._build_tool_stage_summary(
            context.request,
            context.mcp_context,
            tool_result,
        )
        return context

    @classmethod
    def _build_tool_stage_summary(
        cls, request: Any, mcp_context: Any, tool_result: Any
    ) -> dict:
        """Capture stable tool-stage facts for post-LLM analytics."""
        tool_calls = list(getattr(tool_result, "tool_calls", None) or [])
        selected_tools = [
            str(call.get("name", "")).strip()
            for call in tool_calls
            if str(call.get("name", "")).strip()
        ]
        warnings = list(getattr(tool_result, "execution_warnings", None) or [])
        strategy = getattr(mcp_context, "context_strategy", None)
        auto_inserted = list(
            getattr(getattr(strategy, "actual", None), "auto_inserted_tools", []) or []
        )
        retrieval_recovery_used = any(
            str(warning.get("code", "")).strip() == "RETRIEVAL_RECOVERY_USED"
            for warning in warnings
        )
        empty_tools = []
        executed_tools = []
        blocked_tools = []
        for call, message in zip(
            tool_calls, getattr(tool_result, "tool_result_messages", None) or []
        ):
            name = str(call.get("name", "")).strip()
            if cls._tool_result_is_blocked(message):
                if name:
                    blocked_tools.append(name)
                continue
            if name:
                executed_tools.append(name)
            if cls._tool_result_is_empty(message):
                if name:
                    empty_tools.append(name)
        strategy_blocked = list(
            getattr(getattr(strategy, "actual", None), "blocked_tools", []) or []
        )
        blocked_tools = list(dict.fromkeys([*blocked_tools, *strategy_blocked]))
        if blocked_tools:
            blocked = set(blocked_tools)
            executed_tools = [name for name in executed_tools if name not in blocked]
        return {
            "selected_tools": list(dict.fromkeys(selected_tools)),
            "executed_tools": list(dict.fromkeys(executed_tools)),
            "blocked_tools": list(dict.fromkeys(blocked_tools)),
            "tool_selection_source": (
                "user"
                if bool(getattr(request, "active_tools", None))
                else ("llm" if selected_tools else "none")
            ),
            "auto_inserted_tools": list(dict.fromkeys(auto_inserted)),
            "tools_empty_result": list(dict.fromkeys(empty_tools)),
            "retrieval_recovery_used": retrieval_recovery_used,
        }

    @staticmethod
    def _tool_result_is_empty(message: Any) -> bool:
        """Return True when a tool result contains no meaningful evidence."""
        content = _tool_message_content(message)
        if not content or not str(content).strip():
            return True

        stripped = str(content).strip()
        if stripped in {"", "{}", "null", "None", "No results found", "[]"}:
            return True

        try:
            parsed = json.loads(stripped)
        except (json.JSONDecodeError, TypeError):
            return len(stripped) <= 20

        if isinstance(parsed, dict):
            if parsed.get("success") is False:
                return True
            if "raw_chunks" in parsed and not parsed["raw_chunks"]:
                return True
            data = parsed.get("data")
            if data is not None:
                if (
                    isinstance(data, dict)
                    and "raw_chunks" in data
                    and not data["raw_chunks"]
                ):
                    return True
                if not data:
                    return True
            return False
        return False

    @staticmethod
    def _tool_result_is_blocked(message: Any) -> bool:
        parsed = _tool_result_payload(message)
        if not isinstance(parsed, dict):
            return False
        error_code = parsed.get("error_code") or parsed.get("code")
        error_payload = parsed.get("error")
        if not error_code and isinstance(error_payload, dict):
            error_code = error_payload.get("error_code") or error_payload.get("code")
        precondition_codes = {
            "EVIDENCE_SCOPE_REQUIRED",
            "TOOL_REQUIRED_ARTIFACT_MISSING",
            "SCOPE_REQUIRED",
            "CLARIFICATION_REQUIRED",
            "EVIDENCE_UNAVAILABLE",
            "PROVIDER_UNAVAILABLE",
            "PLANNER_INVALID",
            "POLICY_BLOCKED",
            "BUDGET_EXCEEDED",
        }
        status = str(parsed.get("status") or "").strip().upper()
        if parsed.get("success") is not False and status not in {"ERROR", "BLOCKED"}:
            return False
        return bool(error_code and error_code in precondition_codes)


def _tool_result_payload(message: Any) -> Any:
    if isinstance(message, dict):
        if "content" not in message:
            return message
        content = message.get("content")
    else:
        content = getattr(message, "content", None)
    if not content:
        return None
    try:
        return json.loads(str(content))
    except (json.JSONDecodeError, TypeError):
        return content


def _tool_message_content(message: Any) -> Any:
    if isinstance(message, dict):
        return message.get("content")
    return getattr(message, "content", None)
