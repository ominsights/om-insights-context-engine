"""Turn-signal payload helpers for DefaultPostLLMPhase."""

from typing import Any, Dict, List, Optional

from context_engine.models.phase_results import LLMResult, PreLLMResult
from context_engine.models.request import Request
from context_engine.scope_contract import trusted_document_filenames


def build_turn_signal_payload(*, request: Request, llm_result: LLMResult,
							  pre_llm_result: PreLLMResult, tracker: Any,
							  persistence_result: dict, persistence_status: str,
							  mode: str) -> Dict[str, Any]:
	stage_metadata = getattr(getattr(tracker, "context", None), "stage_metadata", {}) or {}
	trace_id = getattr(getattr(tracker, "context", None), "trace_id", None)
	context_strategy = getattr(pre_llm_result.mcp_context, "context_strategy", None)
	strategy_actual = getattr(context_strategy, "actual", None)
	kb_stage = stage_metadata.get("kb_refinement", {}) or {}
	tool_stage = getattr(pre_llm_result.mcp_context, "_tool_stage_summary", {}) or {}
	kb_context = getattr(pre_llm_result.mcp_context, "kb_context", None)
	kb_entry_ids = kb_entry_ids_from_context(kb_context)
	document_ids = normalized_values((request.filters or {}).get("document_id"))
	if not document_ids:
		document_ids = normalized_values((request.filters or {}).get("document_ids"))

	return {
		"signal_version": "turn_signal.v1",
		"request_id": request.request_id,
		"trace_id": trace_id,
		"business_id": request.business_id,
		"session_id": request.session_id,
		"user_id": request.user_id,
		"turn_number": persistence_result.get("total_turns"),
		"query_type": getattr(context_strategy, "query_type", "unknown"),
		"response_mode": getattr(pre_llm_result.mcp_context, "response_mode", None) or request.response_mode or "auto",
		"document_scoped": bool(getattr(context_strategy, "is_document_scoped", False) or document_ids),
		"tool_selection_source": tool_stage.get("tool_selection_source", "none"),
		"tools_selected": list(tool_stage.get("selected_tools", []) or []),
		"tools_auto_inserted": list(tool_stage.get("auto_inserted_tools", []) or []),
		"tools_empty_result": list(tool_stage.get("tools_empty_result", []) or []),
		"retrieval_recovery_used": bool(tool_stage.get("retrieval_recovery_used", False)),
		"cache_tier_hit": getattr(strategy_actual, "cache_tier", None),
		"token_usage": build_token_usage(
			combined_usage=llm_result.token_usage,
			kb_stage_metadata=kb_stage,
		),
		"document_ids": document_ids,
		"document_filenames": normalized_values(trusted_document_filenames(request)),
		"kb_entry_ids": kb_entry_ids,
		"kb_refinement_triggered": bool(getattr(strategy_actual, "kb_refinement_triggered", False)),
		"kb_refinement_accepted": bool(getattr(strategy_actual, "kb_refinement_accepted", False)),
		"persistence_status": persistence_status,
		"persistence_mode": mode,
	}


def build_token_usage(*, combined_usage: Optional[Dict[str, int]],
					  kb_stage_metadata: Dict[str, Any]) -> Dict[str, Dict[str, int]]:
	combined = normalized_token_usage(combined_usage)
	pass2 = normalized_token_usage(kb_stage_metadata.get("pass2_token_usage"))
	pass1 = {
		"input": max(0, combined["input"] - pass2["input"]),
		"output": max(0, combined["output"] - pass2["output"]),
		"total": max(0, combined["total"] - pass2["total"]),
	}
	return {"pass1": pass1, "pass2": pass2, "combined": combined}


def normalized_token_usage(token_usage: Optional[Dict[str, Any]]) -> Dict[str, int]:
	data = token_usage or {}
	return {
		"input": int(data.get("input", 0) or 0),
		"output": int(data.get("output", 0) or 0),
		"total": int(data.get("total", 0) or 0),
	}


def normalized_values(value: Any) -> List[str]:
	if value is None:
		return []
	if isinstance(value, (list, tuple, set)):
		values = value
	else:
		values = [value]
	normalized = []
	seen = set()
	for item in values:
		text = str(item).strip()
		if text and text not in seen:
			seen.add(text)
			normalized.append(text)
	return normalized


def kb_entry_ids_from_context(kb_context: Any) -> List[str]:
	if not kb_context or not getattr(kb_context, "trace", None):
		return []
	seen = set()
	entry_ids = []
	for trace in kb_context.trace:
		entry_id = str(getattr(trace, "entry_id", "") or "").strip()
		if entry_id and entry_id not in seen:
			seen.add(entry_id)
			entry_ids.append(entry_id)
	return entry_ids
