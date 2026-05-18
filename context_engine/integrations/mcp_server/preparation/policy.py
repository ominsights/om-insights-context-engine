"""Selection logging and execution-policy caps for MCP tool calls."""

from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("mcp-client")


def log_selected_tools(tool_calls: list[dict], active_tools, request_filters: dict, business_id: str) -> None:
	logger.info(
		"Tools selected",
		extra={
			"business_id": business_id,
			"selected_count": len(tool_calls),
			"selected_tools": [tc.get("name") for tc in tool_calls] if tool_calls else [],
			"selection_mode": "active_tools" if active_tools else "llm",
			"has_filters": bool(request_filters),
		},
	)


def cap_tool_calls_by_policy(tool_calls: list[dict], policy, business_id: str) -> list[dict]:
	if not policy or not tool_calls:
		return tool_calls
	max_calls = policy.max_tool_calls
	if len(tool_calls) > max_calls:
		logger.info(
			f"Policy capping tool calls: {len(tool_calls)} -> {max_calls}",
			extra={"business_id": business_id},
		)
		return tool_calls[:max_calls]
	return tool_calls
