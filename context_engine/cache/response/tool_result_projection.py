"""Cache-safe projection of tool results for response-cache serving."""

from typing import Any, Dict

from context_engine.cache.response.citation_scorer import score_tool_results
from context_engine.models.mcp_response import extract_source_refs, extract_tools_used


def cache_safe_tool_results(tool_results: list, response_text: str) -> list:
	"""Return only tool/source metadata needed to serve a response-cache hit.

	The projection is intentionally idempotent because write-back helpers and cache
	implementations may both receive already-compacted payloads.
	"""
	compact=[]
	for raw_item in tool_results or []:
		if _is_cache_safe_entry(raw_item):
			entry=_normalize_cache_safe_entry(raw_item)
			if entry:
				compact.append(entry)
			continue
		for item in score_tool_results([raw_item], response_text or ""):
			entry=_project_scored_item(item)
			if entry:
				compact.append(entry)
	return compact


def _is_cache_safe_entry(item: Any) -> bool:
	if not isinstance(item, dict):
		return False
	if "content" in item or "data" in item:
		return False
	return bool(item.get("tool_name") or item.get("sources"))


def _normalize_cache_safe_entry(item: Dict[str, Any]) -> Dict[str, Any]:
	entry={}
	tool_name=str(item.get("tool_name") or "").strip()
	if tool_name:
		entry["tool_name"]=tool_name
	sources=item.get("sources")
	if isinstance(sources, list) and sources:
		entry["sources"]=[source for source in sources if isinstance(source, dict)]
	if "cited" in item:
		entry["cited"]=bool(item.get("cited"))
	if "citation_score" in item:
		entry["citation_score"]=_safe_int(item.get("citation_score"))
	return entry


def _project_scored_item(item: Dict[str, Any]) -> Dict[str, Any]:
	tool_names=extract_tools_used([item])
	sources=[ref.model_dump(mode="json") for ref in extract_source_refs([item])]
	if not sources and isinstance(item.get("sources"), list):
		source_payload={
			"tool_name": tool_names[0] if tool_names else item.get("tool_name"),
			"data": {"sources": item.get("sources")},
		}
		sources=[ref.model_dump(mode="json") for ref in extract_source_refs([source_payload])]
	entry={}
	if tool_names:
		entry["tool_name"]=tool_names[0]
	if sources:
		entry["sources"]=sources
	if "cited" in item:
		entry["cited"]=bool(item.get("cited"))
	if "citation_score" in item:
		entry["citation_score"]=_safe_int(item.get("citation_score"))
	return entry


def _safe_int(value: Any) -> int:
	try:
		return int(value or 0)
	except (TypeError, ValueError):
		return 0
