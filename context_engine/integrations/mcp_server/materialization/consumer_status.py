"""Consumer bookkeeping for missing or optional MCP artifacts."""

from .artifact_contracts import optional_materialization_artifacts, required_artifacts


def mark_optional_materialization_consumers(
	client,
	tool_calls: list[dict],
	tool_by_name: dict,
	artifact_type: str,
	*,
	has_scope: bool,
) -> None:
	"""Make optional scoped context wait for the provider once CE chose to fetch it."""
	for call in tool_calls:
		metadata = client._tool_metadata(tool_by_name.get(call.get("name")))
		if artifact_type not in optional_materialization_artifacts(metadata, scoped=has_scope):
			continue
		wait_for = call.setdefault("_optional_materialized_artifacts", [])
		if artifact_type not in wait_for:
			wait_for.append(artifact_type)


def unsatisfied_artifact_consumers(
	client,
	tool_calls: list[dict],
	tool_by_name: dict,
	artifact_type: str,
) -> list[str]:
	"""Return hard evidence consumers that cannot be satisfied for this turn."""
	skipped: list[str] = []
	for call in tool_calls:
		name = call.get("name")
		metadata = client._tool_metadata(tool_by_name.get(name))
		if artifact_type in required_artifacts(metadata):
			skipped.append(str(name))
	return skipped


def mark_blocked_tools(mcp_context, tool_names: list[str], *, reason: str) -> None:
	"""Record blocked tools in the context strategy trace."""
	strategy = getattr(mcp_context, "context_strategy", None)
	actual = getattr(strategy, "actual", None)
	if not strategy or not actual:
		return
	existing = list(getattr(actual, "blocked_tools", []) or [])
	reasons = list(getattr(actual, "blocked_tool_reasons", []) or [])
	for name in tool_names:
		if name and name not in existing:
			existing.append(name)
			reasons.append({"tool": name, "reason": reason})
	strategy.mark_actual(blocked_tools=existing, blocked_tool_reasons=reasons)
