"""Citation-overlap scoring for response-cache metadata."""

import re


def score_tool_results(tool_results: list, response_text: str) -> list:
	"""
	Score chunks by citation overlap with the LLM response.

	Converts ToolMessage objects or dicts into pure dicts with citation metadata.
	"""
	if not tool_results:
		return []

	resp_words = set(re.findall(r"\b[a-z]{4,}\b", (response_text or "").lower()))
	scored_results = []
	for message in tool_results:
		content_str = ""
		data = {}
		if hasattr(message, "content") and hasattr(message, "tool_call_id"):
			content_str = getattr(message, "content", "") or ""
			data = {
				"content": content_str,
				"tool_name": getattr(message, "name", ""),
				"tool_call_id": getattr(message, "tool_call_id", ""),
			}
		elif isinstance(message, dict):
			content_str = str(message.get("content", message.get("data", "")))
			data = dict(message)
		else:
			content_str = str(message)
			data = {"content": content_str}

		chunk_words = set(re.findall(r"\b[a-z]{4,}\b", content_str.lower()))
		overlap = len(resp_words & chunk_words)
		data["cited"] = overlap >= 4
		data["citation_score"] = 1 if overlap >= 4 else 0
		scored_results.append(data)

	return scored_results
