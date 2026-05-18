"""Tool-result prioritization and truncation helpers for context optimization."""

import json
from typing import Any, Callable, Dict, List, Optional, Tuple

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage


def tool_result_priority(
	message: BaseMessage,
	tool_metadata_by_name: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[int, int]:
	"""Rank evidence providers ahead of downstream synthesis/consumer tools."""
	tool_name = str(getattr(message, "name", "") or "")
	metadata = (tool_metadata_by_name or {}).get(tool_name, {})
	provides = metadata.get("provides") or []
	category = str(metadata.get("category", "") or "").lower()
	category_rank = {
		"search": 0,
		"analysis": 1,
		"generation": 2,
		"lookup": 3,
	}.get(category, 4)
	return (0 if provides else 1, category_rank)


def prioritize_tool_results(
	tool_results: List[BaseMessage],
	max_tokens: int,
	*,
	count_message_tokens: Callable[[BaseMessage], int],
	truncate_message: Callable[[BaseMessage, int], BaseMessage],
	tool_metadata_by_name: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[List[BaseMessage], int]:
	"""Prioritize and truncate tool results to fit the evidence budget."""
	if not tool_results:
		return [], 0

	total_tokens = sum(count_message_tokens(msg) for msg in tool_results)
	if total_tokens <= max_tokens:
		return tool_results, 0

	selected: List[Tuple[int, BaseMessage]] = []
	remaining_tokens = max_tokens
	dropped_count = 0
	truncated_once = False

	candidates = sorted(
		enumerate(tool_results),
		key=lambda item: (tool_result_priority(item[1], tool_metadata_by_name), item[0]),
	)
	for original_index, result in candidates:
		result_tokens = count_message_tokens(result)
		if result_tokens <= remaining_tokens:
			selected.append((original_index, result))
			remaining_tokens -= result_tokens
		elif not truncated_once and remaining_tokens > 100:
			truncated_msg = truncate_message(result, remaining_tokens)
			selected.append((original_index, truncated_msg))
			remaining_tokens -= count_message_tokens(truncated_msg)
			dropped_count += 1
			truncated_once = True
		else:
			dropped_count += 1

	selected.sort(key=lambda item: item[0])
	return [result for _, result in selected], dropped_count


def truncate_envelope_or_raw(
	message: BaseMessage,
	max_tokens: int,
	*,
	token_counter: Callable[[str], int],
	truncate_text: Callable[[str, int], str],
) -> BaseMessage:
	"""Truncate a tool result, preserving envelope summary/citations when possible."""
	content = str(message.content)

	try:
		parsed = json.loads(content)
		if isinstance(parsed, dict) and "tool_name" in parsed and "status" in parsed:
			parsed["data"] = None
			parsed["truncated"] = True
			slim = json.dumps(parsed)
			if token_counter(slim) <= max_tokens:
				return create_message_from_type(message, slim)
			parsed["summary"] = truncate_text(parsed.get("summary", ""), max_tokens // 2)
			return create_message_from_type(message, json.dumps(parsed))
	except (json.JSONDecodeError, TypeError):
		pass

	return create_message_from_type(message, truncate_text(content, max_tokens))


def create_message_from_type(original: BaseMessage, content: str) -> BaseMessage:
	"""Create a new message of the same type with new content."""
	if isinstance(original, HumanMessage):
		return HumanMessage(content=content)
	if isinstance(original, AIMessage):
		return AIMessage(
			content=content,
			additional_kwargs=getattr(original, "additional_kwargs", {}) or {},
			response_metadata=getattr(original, "response_metadata", {}) or {},
			tool_calls=getattr(original, "tool_calls", []) or [],
			invalid_tool_calls=getattr(original, "invalid_tool_calls", []) or [],
		)
	if isinstance(original, ToolMessage):
		return ToolMessage(
			content=content,
			tool_call_id=getattr(original, "tool_call_id", ""),
			name=getattr(original, "name", None),
		)
	if isinstance(original, SystemMessage):
		return SystemMessage(content=content)
	return AIMessage(content=content)
