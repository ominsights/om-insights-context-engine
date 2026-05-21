"""Citation-overlap scoring for cache metadata."""

import re

from context_engine.models.mcp_response import extract_source_refs, extract_tools_used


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


def cache_safe_tool_results(tool_results: list, response_text: str) -> list:
	"""Return only the tool/source metadata needed to serve a response-cache hit."""
	compact=[]
	for item in score_tool_results(tool_results or [], response_text or ""):
		tool_names=extract_tools_used([item])
		sources=[ref.model_dump(mode="json") for ref in extract_source_refs([item])]
		entry={}
		if tool_names:
			entry["tool_name"]=tool_names[0]
		if sources:
			entry["sources"]=sources
		if "cited" in item:
			entry["cited"]=bool(item.get("cited"))
		if "citation_score" in item:
			entry["citation_score"]=int(item.get("citation_score") or 0)
		if entry:
			compact.append(entry)
	return compact
