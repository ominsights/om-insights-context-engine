"""Exact-cache-hit grounding metadata and hook dispatch helpers."""

import asyncio
from typing import Any, Dict, List, Optional

from context_engine.core.interfaces import PostTurnHookProtocol
from context_engine.models.context_strategy import ContextStrategyTrace
from context_engine.models.grounding import GroundingAction, GroundingGuardResult, GroundingMode
from context_engine.models.mcp_response import CEResponseData
from context_engine.models.request import Request
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("cache-interceptor")


def cache_context_strategy(*, cache_tier: str, cache_hit: bool,
						   base: Optional[Dict[str, Any]] = None,
						   request: Optional[Request] = None,
						   cached: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
	trace = ContextStrategyTrace(**base) if isinstance(base, dict) else ContextStrategyTrace()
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


def build_cache_hit_hook_payload(*, request: Request, trace_id: str, tier: str,
								 cached: Dict[str, Any], response: CEResponseData) -> Dict[str, Any]:
	tool_results = list(cached.get("tool_results", []) or [])
	return {
		"event_name": "cache_hit_served",
		"request_id": request.request_id,
		"trace_id": trace_id,
		"business_id": request.business_id,
		"session_id": request.session_id,
		"conversation_id": request.conversation_id,
		"user_id": request.user_id,
		"query": request.query,
		"response_text": response.response,
		"response_mode": response.response_mode,
		"cache_tier": tier,
		"filters": dict(request.filters or {}),
		"active_tools": list(request.active_tools or []),
		"context_strategy": dict(response.context_strategy or {}),
		"grounding_guard_result": cached_grounding_guard_result(
			cached,
			request=request,
		).model_dump(mode="json"),
		"tool_results": tool_results,
		"tool_result_count": len(tool_results),
	}


def cached_grounding_guard_result(cached: Dict[str, Any], *, request: Optional[Request]) -> GroundingGuardResult:
	explicit = cached.get("grounding_guard_result")
	if isinstance(explicit, GroundingGuardResult):
		return explicit
	if isinstance(explicit, dict):
		try:
			return GroundingGuardResult(**explicit)
		except Exception:
			pass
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


def grounding_guard_result_from_strategy(context_strategy: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
	if not isinstance(context_strategy, dict):
		return None
	actual = context_strategy.get("actual") or {}
	required = ("grounding_mode", "grounding_passed", "grounding_action", "grounding_reason", "guard_schema_version")
	if not isinstance(actual, dict) or not all(actual.get(key) is not None for key in required):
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


async def run_cache_hit_hooks(
	*,
	hooks: List[PostTurnHookProtocol],
	hook_timeout_seconds: float,
	payload: Dict[str, Any],
) -> None:
	results = await asyncio.gather(
		*[run_cache_hit_hook(hook=hook, payload=payload, timeout_seconds=hook_timeout_seconds) for hook in hooks],
		return_exceptions=True,
	)
	succeeded = sum(1 for ok in results if ok is True)
	logger.info(
		"Cache-hit hook dispatch complete",
		event="cache_hit_hooks_complete",
		request_id=payload.get("request_id"),
		business_id=payload.get("business_id"),
		session_id=payload.get("session_id"),
		succeeded=succeeded,
		failed=len(results) - succeeded,
	)


async def run_cache_hit_hook(*, hook: PostTurnHookProtocol, payload: Dict[str, Any], timeout_seconds: float) -> bool:
	hook_name = hook.__class__.__name__
	try:
		await asyncio.wait_for(
			hook.handle(event_name="cache_hit_served", payload=dict(payload)),
			timeout=timeout_seconds,
		)
		return True
	except Exception as e:
		logger.warning(
			f"Cache-hit hook failed: {hook_name}: {e}",
			event="cache_hit_hook_failed",
			hook=hook_name,
			request_id=payload.get("request_id"),
			business_id=payload.get("business_id"),
			session_id=payload.get("session_id"),
			error_type=type(e).__name__,
		)
		return False
