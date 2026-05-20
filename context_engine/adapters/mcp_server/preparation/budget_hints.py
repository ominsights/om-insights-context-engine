"""Context-budget hints for retrieval-style MCP tool calls."""


def apply_result_budget_hints(client, tool_calls: list[dict], tools: list, mcp_context) -> None:
	"""Push context-plan evidence budgets down to retrieval-style tools when supported."""
	if not tool_calls:
		return
	tool_by_name = {getattr(tool, "name", ""): tool for tool in tools}
	strategy = getattr(mcp_context, "context_strategy", None)
	planned = getattr(strategy, "planned", {}) if strategy else {}
	evidence_budget_pct = float(planned.get("evidence_budget_pct", 0.60) or 0.60)
	estimated_evidence_tokens = max(1000, int(48000 * evidence_budget_pct))
	request_budget = request_token_budget(mcp_context)
	if request_budget:
		estimated_evidence_tokens = min(estimated_evidence_tokens, max(500, int(request_budget * 0.65)))
	estimated_items = max(1, min(30, estimated_evidence_tokens // 500))

	for call in tool_calls:
		tool = tool_by_name.get(call.get("name"))
		if client._tool_category(tool) not in client.retrieval_tool_categories:
			continue
		args = call.setdefault("args", {})
		metadata = client._tool_metadata(tool)
		input_properties = (metadata.get("input_schema") or {}).get("properties", {})
		if "limit" in input_properties and args.get("limit"):
			try:
				args["limit"] = _clamp_to_schema(int(args["limit"]), input_properties["limit"], estimated_items)
			except (TypeError, ValueError):
				pass
		elif "max_results" in input_properties and args.get("max_results"):
			try:
				args["max_results"] = _clamp_to_schema(int(args["max_results"]), input_properties["max_results"], estimated_items)
			except (TypeError, ValueError):
				pass
		elif "limit" in input_properties:
			args["limit"] = _clamp_to_schema(estimated_items, input_properties["limit"], estimated_items)
		elif "max_results" in input_properties:
			args["max_results"] = _clamp_to_schema(estimated_items, input_properties["max_results"], estimated_items)


def request_token_budget(mcp_context) -> int | None:
	metadata = getattr(getattr(mcp_context, "request", None), "metadata", None) or {}
	value = metadata.get("effective_token_budget") or metadata.get("token_budget")
	try:
		parsed = int(value)
	except (TypeError, ValueError):
		return None
	if parsed <= 0:
		return None
	return parsed


def _clamp_to_schema(value: int, schema: object, estimated_items: int) -> int:
	"""Clamp item-count hints to the tool's declared JSON Schema bounds."""
	bounds=schema if isinstance(schema, dict) else {}
	minimum=_integer_bound(bounds.get("minimum"), default=1)
	maximum=_integer_bound(bounds.get("maximum"), default=estimated_items)
	if maximum < minimum:
		maximum=minimum
	return max(minimum, min(int(value), maximum, estimated_items))


def _integer_bound(value: object, *, default: int) -> int:
	try:
		parsed=int(value)
	except (TypeError, ValueError):
		return default
	return parsed
