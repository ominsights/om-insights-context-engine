"""Response-cache context-strategy and grounding metadata helpers."""

from typing import Any, Dict, Optional

from context_engine.models.context_strategy import ContextStrategyTrace
from context_engine.grounding.models import (
    GroundingAction,
    GroundingGuardResult,
    GroundingMode,
)
from context_engine.models.mcp_response import CEResponseData
from context_engine.models.request import Request

_CACHE_ACTUAL_KEYS = {
    "cache_hit",
    "cache_tier",
    "tools_skipped",
    "grounding_mode",
    "grounding_passed",
    "grounding_action",
    "grounding_reason",
    "guard_schema_version",
}

_CACHE_TOP_LEVEL_KEYS = {
    "schema_version",
    "recipe_name",
    "query_type",
    "layout_hint",
    "is_document_scoped",
}


def cache_context_strategy(
    *,
    cache_tier: str,
    cache_hit: bool,
    base: Optional[Dict[str, Any]] = None,
    request: Optional[Request] = None,
    cached: Optional[Dict[str, Any]] = None,
    recipe_name: Optional[str] = None,
) -> Dict[str, Any]:
    trace = (
        ContextStrategyTrace(**base)
        if isinstance(base, dict)
        else ContextStrategyTrace()
    )
    if recipe_name:
        trace.recipe_name = recipe_name
    trace.mark_actual(cache_hit=cache_hit, cache_tier=cache_tier, tools_skipped=True)
    grounding_result = cached_grounding_guard_result(cached or {}, request=request)
    if grounding_result:
        trace.mark_actual(
            grounding_mode=grounding_result.grounding_mode.value,
            grounding_passed=grounding_result.grounding_passed,
            grounding_action=grounding_result.grounding_action.value,
            grounding_reason=grounding_result.grounding_reason,
            guard_schema_version=grounding_result.guard_schema_version,
        )
    return trace.to_response_dict()


def merge_cache_strategy(
    result: CEResponseData, *, cache_hit: bool, cache_tier: Optional[str]
) -> None:
    """Attach cache facts to an existing response-safe context strategy."""
    raw = result.context_strategy
    if isinstance(raw, dict):
        trace = ContextStrategyTrace(**raw)
    else:
        trace = ContextStrategyTrace()
    trace.mark_actual(cache_hit=cache_hit, cache_tier=cache_tier)
    if cache_hit:
        trace.mark_actual(tools_skipped=True)
    result.context_strategy = trace.to_response_dict()


def cache_safe_context_strategy(
    context_strategy: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Return the minimal public strategy metadata worth storing in Redis."""
    if not isinstance(context_strategy, dict):
        return {"schema_version": "context_strategy.v1", "actual": {}}
    safe = {
        key: context_strategy.get(key)
        for key in _CACHE_TOP_LEVEL_KEYS
        if context_strategy.get(key) is not None
    }
    actual = context_strategy.get("actual")
    if isinstance(actual, dict):
        safe["actual"] = {
            key: actual.get(key)
            for key in _CACHE_ACTUAL_KEYS
            if actual.get(key) is not None
        }
    if "schema_version" not in safe:
        safe["schema_version"] = "context_strategy.v1"
    safe.setdefault("actual", {})
    return safe


def cached_grounding_guard_result(
    cached: Dict[str, Any], *, request: Optional[Request]
) -> GroundingGuardResult:
    from_strategy = grounding_guard_result_from_strategy(cached.get("context_strategy"))
    if from_strategy:
        try:
            return GroundingGuardResult(**from_strategy)
        except Exception:
            pass
    return GroundingGuardResult(
        grounding_mode=grounding_mode_for_request(request),
        grounding_passed=False,
        grounding_action=GroundingAction.WOULD_REVALIDATE_CACHE,
        grounding_reason="cache_entry_missing_guard_metadata",
    )


def grounding_guard_result_from_strategy(
    context_strategy: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    if not isinstance(context_strategy, dict):
        return None
    actual = context_strategy.get("actual") or {}
    required = (
        "grounding_mode",
        "grounding_passed",
        "grounding_action",
        "grounding_reason",
        "guard_schema_version",
    )
    if not isinstance(actual, dict) or not all(
        actual.get(key) is not None for key in required
    ):
        return None
    return {
        "grounding_mode": actual.get("grounding_mode"),
        "grounding_passed": actual.get("grounding_passed"),
        "grounding_action": actual.get("grounding_action"),
        "grounding_reason": actual.get("grounding_reason"),
        "guard_schema_version": actual.get("guard_schema_version"),
    }


def grounding_mode_for_request(request: Optional[Request]) -> GroundingMode:
    filters = dict(getattr(request, "filters", None) or {}) if request else {}
    if any(filters.get(key) for key in ("document_id", "document_ids", "project_id")):
        return GroundingMode.DOCUMENT_GROUNDED
    return GroundingMode.GENERAL_REASONING
