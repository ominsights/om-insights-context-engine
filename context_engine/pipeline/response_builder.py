"""Response and context-strategy helpers for pipeline outputs."""

from typing import Any, Dict, Optional, Sequence

from context_engine.models.context_strategy import ContextStrategyTrace
from context_engine.models.mcp_response import (
    CEResponseData,
    TokenUsageSummary,
    build_structured_data,
    extract_source_refs,
    extract_tools_used,
)
from context_engine.models.phase_results import PreLLMResult
from context_engine.models.request import Request
from context_engine.scope import (
    has_trusted_document_scope,
    record_context_has_non_document_sources,
    record_context_has_sources,
)
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine")


def extract_tool_messages(messages) -> list:
    """Extract ToolMessage objects from the final message sequence for cache storage."""
    from langchain_core.messages import ToolMessage

    if not messages:
        return []
    return [m for m in messages if isinstance(m, ToolMessage)]


def internal_tool_messages(pre_llm_result: PreLLMResult) -> list:
    """Return full internal tool messages, falling back to prompt messages for legacy tests."""
    context = getattr(pre_llm_result, "mcp_context", None)
    internal = list(getattr(context, "tool_results", None) or [])
    if internal:
        return internal
    return extract_tool_messages(getattr(pre_llm_result, "final_messages", None))


def strategy_to_dict(strategy: Any) -> Dict[str, Any]:
    """Convert a strategy trace to its response-safe dict."""
    if hasattr(strategy, "to_response_dict"):
        return strategy.to_response_dict()
    if hasattr(strategy, "model_dump"):
        return strategy.model_dump()
    return ContextStrategyTrace().to_response_dict()


def context_strategy_with_recipe_name(
    context_strategy: Optional[Dict[str, Any]], recipe_name: Optional[str]
) -> Dict[str, Any]:
    """Attach the named route recipe without dropping existing trace fields."""
    if isinstance(context_strategy, dict):
        strategy = dict(context_strategy)
    else:
        strategy = ContextStrategyTrace().to_response_dict()
    if recipe_name:
        strategy["recipe_name"] = recipe_name
    return strategy


def cache_context_trace(
    *,
    cache_tier: str,
    cache_hit: bool,
    base: Optional[Dict[str, Any]] = None,
    recipe_name: Optional[str] = None,
) -> ContextStrategyTrace:
    """Build a live strategy trace object for cache paths that skip planning."""
    trace = (
        ContextStrategyTrace(**base)
        if isinstance(base, dict)
        else ContextStrategyTrace()
    )
    if recipe_name:
        trace.recipe_name = recipe_name
    trace.mark_actual(cache_hit=cache_hit, cache_tier=cache_tier, tools_skipped=True)
    return trace


def cache_context_strategy(
    *,
    cache_tier: str,
    cache_hit: bool,
    base: Optional[Dict[str, Any]] = None,
    recipe_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Return the response-safe cache strategy contract."""
    return cache_context_trace(
        cache_tier=cache_tier,
        cache_hit=cache_hit,
        base=base,
        recipe_name=recipe_name,
    ).to_response_dict()


def build_public_response(
    *,
    request: Request,
    tracker: Any,
    response_text: str,
    response_mode: str,
    context_strategy: Dict[str, Any],
    debug_logs: Sequence[str],
    tool_results: Sequence[Any],
    combined_token_usage: Optional[Dict[str, Any]],
    preferred_tools: Optional[Sequence[str]] = None,
) -> CEResponseData:
    """Build the public CE response envelope without changing answer text."""
    stage_metadata = (
        getattr(getattr(tracker, "context", None), "stage_metadata", {}) or {}
    )
    kb_stage_metadata = stage_metadata.get("kb_refinement", {}) or {}
    pass2_usage = kb_stage_metadata.get("pass2_token_usage")
    trace_id = getattr(getattr(tracker, "context", None), "trace_id", None)
    tools_used = extract_tools_used(tool_results, preferred_tools=preferred_tools)
    blocked_tools = set(
        (context_strategy or {}).get("actual", {}).get("blocked_tools") or []
    )
    if blocked_tools:
        tools_used = [tool for tool in tools_used if tool not in blocked_tools]
    sources = extract_source_refs(tool_results)
    actual = dict((context_strategy or {}).get("actual") or {})
    answer_basis = _answer_basis(
        request=request,
        scope_mode=str(actual.get("scope_mode") or ""),
        tools_used=tools_used,
        sources=sources,
        blocked_tools=list(actual.get("blocked_tools") or []),
    )
    if context_strategy and isinstance(context_strategy.get("actual"), dict):
        context_strategy["actual"] = {**context_strategy["actual"], "answer_basis": answer_basis}
    filters = getattr(request, "filters", None) or {}
    document_scoped = has_trusted_document_scope(request) or bool(
        filters.get("document_id")
    )
    if document_scoped and tools_used and not sources:
        logger.warning(
            "Document-scoped response has no typed source refs",
            component="ContextEngineService",
            business_id=request.business_id,
            session_id=getattr(request, "session_id", None),
            request_id=getattr(request, "request_id", None),
            trace_id=trace_id,
            tool_count=len(tools_used),
            tool_names=tools_used[:8],
            source_count=0,
        )

    return CEResponseData(
        request_id=getattr(request, "request_id", None),
        trace_id=trace_id,
        response=response_text,
        response_mode=response_mode or "auto",
        structured_data=build_structured_data(response_text, response_mode),
        tools_used=tools_used,
        sources=sources,
        token_usage=TokenUsageSummary.from_usage(
            combined_usage=combined_token_usage,
            pass2_usage=pass2_usage,
        ),
        context_strategy=context_strategy or ContextStrategyTrace().to_response_dict(),
        execution_warnings=[
            w.model_dump()
            for w in getattr(tracker, "warnings", [])
            if getattr(w, "severity", "warning") != "info"
        ],
        debug_logs=list(debug_logs or []),
    )


def _answer_basis(
    *,
    request: Request,
    scope_mode: str,
    tools_used: Sequence[str],
    sources: Sequence[Any],
    blocked_tools: Sequence[str],
) -> str:
    """Classify what the public answer was based on for UI transparency."""
    mode = scope_mode.strip().lower()
    has_record_context = record_context_has_sources(request)
    has_substantive_record_context = record_context_has_non_document_sources(request)
    if sources:
        if mode == "workspace_search":
            return "workspace_documents"
        if mode == "document":
            return "selected_document"
        if mode in {"record", "continued"}:
            if has_substantive_record_context:
                return "selected_record_mixed"
            return "selected_record_documents"
        return "documents"
    if mode in {"record", "empty_record", "continued"} and has_record_context:
        return "selected_record_context"
    if mode == "empty_record":
        return "no_record_context"
    if tools_used:
        return "external_or_tool"
    if blocked_tools and mode == "empty_record":
        return "no_record_context"
    return "model"
