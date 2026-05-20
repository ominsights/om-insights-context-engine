"""Response-safe request completion metadata for launch observability."""

from __future__ import annotations

from typing import Any


def build_completion_metadata(context: Any, *, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return compact runtime facts for the final request-complete log."""

    pre_llm_result = getattr(context, "pre_llm_result", None)
    mcp_context = getattr(pre_llm_result, "mcp_context", None)
    strategy = (
        getattr(context, "context_strategy", None)
        or getattr(mcp_context, "context_strategy", None)
    )
    actual = getattr(strategy, "actual", None)
    tool_summary = getattr(mcp_context, "_tool_stage_summary", {}) or {}

    metadata = {
        "recipe_name": getattr(context, "recipe_name", None),
        "response_mode": getattr(context, "response_mode", None),
        "cache_hit": _actual_value(actual, "cache_hit", False),
        "cache_tier": _actual_value(actual, "cache_tier", getattr(context, "cache_tier", None)),
        "tool_calls_count": _actual_value(actual, "tool_calls_count", 0),
        "tool_result_count": _actual_value(actual, "tool_result_count", 0),
        "selected_tools": tool_summary.get("selected_tools") or [],
        "executed_tools": tool_summary.get("executed_tools") or [],
        "blocked_tools": _actual_value(actual, "blocked_tools", []) or tool_summary.get("blocked_tools") or [],
        "evidence_planning_status": _actual_value(actual, "evidence_planning_status", None),
        "evidence_planning_mode": _actual_value(actual, "evidence_planning_mode", None),
        "evidence_plan_node_count": _actual_value(actual, "evidence_plan_node_count", 0),
        "llm_model_label": _actual_value(actual, "llm_model_label", None),
        "llm_tier": _actual_value(actual, "llm_tier", None),
        "grounding_action": _actual_value(actual, "grounding_action", None),
        "grounding_passed": _actual_value(actual, "grounding_passed", None),
    }
    metadata.update(extra or {})
    return metadata


def _actual_value(actual: Any, field: str, default: Any) -> Any:
    if actual is None:
        return default
    if isinstance(actual, dict):
        return actual.get(field, default)
    return getattr(actual, field, default)
