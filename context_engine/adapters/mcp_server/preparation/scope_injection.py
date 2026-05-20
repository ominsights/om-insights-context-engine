"""Trusted request-scope injection for MCP tool calls."""

from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("mcp-client")


def inject_request_filters(client, tool_calls: list[dict], tool_by_name: dict, request_filters: dict) -> None:
	"""Push request-level filters such as document_id/project_id into MCP tool args."""
	if not request_filters:
		return
	for tc in tool_calls:
		tool = tool_by_name.get(tc.get("name"))
		properties = client._tool_input_properties(tool)
		if not properties:
			continue
		declared_filters = {key: value for key, value in request_filters.items() if key in properties}
		if not declared_filters:
			continue
		if tc.get("args") is None:
			tc["args"] = {}
		_remove_conflicting_selector_scope(tc["args"], declared_filters)
		tc["args"].update(declared_filters)


def _remove_conflicting_selector_scope(args: dict, trusted_filters: dict) -> None:
	"""Make request scope authoritative over LLM-proposed tool-call scope."""
	if not args:
		return
	if trusted_filters.get("document_ids") and "document_id" not in trusted_filters:
		args.pop("document_id", None)
	if trusted_filters.get("document_id"):
		args.pop("document_ids", None)


def inject_request_document_scope(
	client,
	tool_calls: list[dict],
	tool_by_name: dict,
	mcp_context,
	business_id: str,
) -> None:
	"""
	Push the request's trusted document list into tools that declare list scope.

	The UI/BS boundary often knows filenames before canonical document IDs.
	MCP's document search resolver accepts either value, so CE can preserve
	the user-selected scope without doing a cross-service DB lookup here.
	"""
	document_values = client._request_document_scope_values(mcp_context)
	if not document_values:
		return
	injected_tools = []
	for call in tool_calls:
		tool = tool_by_name.get(call.get("name"))
		properties = client._tool_input_properties(tool)
		if not properties:
			continue
		args = call.get("args") or {}
		if args.get("document_id") or args.get("document_ids") or args.get("project_id"):
			continue
		if "document_ids" in properties:
			args["document_ids"] = list(document_values)
			call["args"] = args
			injected_tools.append({"name": call.get("name"), "scope_field": "document_ids"})
		elif len(document_values) == 1 and "document_id" in properties:
			args["document_id"] = document_values[0]
			call["args"] = args
			injected_tools.append({"name": call.get("name"), "scope_field": "document_id"})
	if injected_tools:
		logger.info(
			"Injected request document scope into schema-declared tool calls",
			extra={
				"business_id": business_id,
				"document_count": len(document_values),
				"selected_tools": injected_tools,
			},
		)
