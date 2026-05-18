"""Tool-call dedupe rules before execution."""

import json

from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("mcp-client")


def dedupe_identical_tool_calls(tool_calls: list[dict], business_id: str) -> list[dict]:
	if len(tool_calls) <= 1:
		return tool_calls
	seen = set()
	deduped = []
	for tc in tool_calls:
		key = (tc.get("name"), json.dumps(tc.get("args", {}), sort_keys=True))
		if key not in seen:
			seen.add(key)
			deduped.append(tc)
	if len(deduped) < len(tool_calls):
		logger.info(
			f"Deduped tool calls: {len(tool_calls)} -> {len(deduped)}",
			extra={
				"business_id": business_id,
				"original": [tc.get("name") for tc in tool_calls],
				"deduped": [tc.get("name") for tc in deduped],
			},
		)
	return deduped


def collapse_duplicate_read_only_calls(
	client,
	tool_calls: list[dict],
	tool_by_name: dict,
	active_tools,
	business_id: str,
) -> list[dict]:
	if len(tool_calls) <= 1:
		return tool_calls
	seen_names = set()
	deduped_by_name = []
	collapsed = False
	for tc in tool_calls:
		name = tc.get("name")
		tool = tool_by_name.get(name)
		metadata = client._tool_metadata(tool)
		side_effect = str(metadata.get("side_effect", "") or "read").lower()
		allow_multi_select = bool(metadata.get("allow_multi_select", False))
		if not active_tools and side_effect == "read" and not allow_multi_select:
			if name in seen_names:
				collapsed = True
				continue
			seen_names.add(name)
		deduped_by_name.append(tc)
	if collapsed:
		logger.info(
			f"Collapsed duplicate read-only tool selections: {len(tool_calls)} -> {len(deduped_by_name)}",
			extra={
				"business_id": business_id,
				"original": [tc.get("name") for tc in tool_calls],
				"deduped": [tc.get("name") for tc in deduped_by_name],
			},
		)
	return deduped_by_name
