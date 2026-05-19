"""Post-turn Knowledge Base usage helpers."""

from typing import Any, Dict, List, Optional


def build_token_usage(
    *, combined_usage: Optional[Dict[str, int]], kb_stage_metadata: Dict[str, Any]
) -> Dict[str, Dict[str, int]]:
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
