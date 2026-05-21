"""Post-turn hook payload and dispatch helpers."""

import asyncio
from typing import Any, Dict, List, Optional

from context_engine.pipeline.executors.post_llm.protocols import PostTurnHookProtocol
from context_engine.models.phase_results import LLMResult, PreLLMResult
from context_engine.models.request import Request
from context_engine.pipeline.executors.post_llm.kb_usage import (
    build_token_usage,
    kb_entry_ids_from_context,
    normalized_values,
)
from context_engine.scope import trusted_document_filenames
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine")


def build_post_turn_hook_payload(
    *,
    request: Request,
    llm_result: LLMResult,
    pre_llm_result: PreLLMResult,
    tracker: Any,
) -> Dict[str, Any]:
    """Snapshot immutable hook payload data before scheduling background work."""
    stage_metadata = dict(
        getattr(getattr(tracker, "context", None), "stage_metadata", {}) or {}
    )
    trace_id = getattr(getattr(tracker, "context", None), "trace_id", None)
    context_strategy = getattr(pre_llm_result.mcp_context, "context_strategy", None)
    strategy_actual = getattr(context_strategy, "actual", None)
    response_mode = (
        getattr(pre_llm_result.mcp_context, "response_mode", None)
        or request.response_mode
        or "auto"
    )
    tool_results = serialize_tool_results_for_hooks(pre_llm_result)
    grounding_guard_result = grounding_guard_result_for_hooks(pre_llm_result)
    kb_stage = stage_metadata.get("kb_refinement", {}) or {}
    kb_context = getattr(pre_llm_result.mcp_context, "kb_context", None)
    document_ids = normalized_values((request.filters or {}).get("document_id"))
    if not document_ids:
        document_ids = normalized_values((request.filters or {}).get("document_ids"))
    metadata = dict(request.metadata or {})
    execution_policy = (
        dict(metadata.get("execution_policy"))
        if isinstance(metadata.get("execution_policy"), dict)
        else {}
    )
    return {
        "event_name": "turn_completed",
        "request_id": request.request_id,
        "trace_id": trace_id,
        "business_id": request.business_id,
        "session_id": request.session_id,
        "conversation_id": request.conversation_id,
        "user_id": request.user_id,
        "query": request.query,
        "response_text": llm_result.response_text,
        "response_mode": response_mode,
        "filters": dict(request.filters or {}),
        "metadata": metadata,
        "execution_policy": execution_policy,
        "active_tools": list(request.active_tools or []),
        "token_usage": dict(llm_result.token_usage or {}),
        "token_usage_by_pass": build_token_usage(
            combined_usage=llm_result.token_usage,
            kb_stage_metadata=kb_stage,
        ),
        "context_strategy": (
            context_strategy.to_response_dict()
            if hasattr(context_strategy, "to_response_dict")
            else context_strategy.model_dump()
            if hasattr(context_strategy, "model_dump")
            else {}
        ),
        "tool_stage": dict(
            getattr(pre_llm_result.mcp_context, "_tool_stage_summary", {}) or {}
        ),
        "tool_results": tool_results,
        "tool_result_count": len(tool_results),
        "grounding_guard_result": grounding_guard_result,
        "stage_metadata": stage_metadata,
        "query_type": getattr(context_strategy, "query_type", "unknown"),
        "document_scoped": bool(
            getattr(context_strategy, "is_document_scoped", False) or document_ids
        ),
        "document_ids": document_ids,
        "document_filenames": normalized_values(trusted_document_filenames(request)),
        "kb_entry_ids": kb_entry_ids_from_context(kb_context),
        "kb_refinement_triggered": bool(
            getattr(strategy_actual, "kb_refinement_triggered", False)
        ),
        "kb_refinement_accepted": bool(
            getattr(strategy_actual, "kb_refinement_accepted", False)
        ),
    }


def serialize_tool_results_for_hooks(
    pre_llm_result: PreLLMResult,
) -> list[Dict[str, Any]]:
    """Snapshot ToolMessage-like evidence into JSON-safe hook payloads."""
    tool_messages = list(
        getattr(getattr(pre_llm_result, "mcp_context", None), "tool_results", None)
        or []
    )
    if not tool_messages:
        tool_messages = [
            message
            for message in (getattr(pre_llm_result, "final_messages", None) or [])
            if hasattr(message, "content") and hasattr(message, "tool_call_id")
        ]
    serialized = []
    for message in tool_messages:
        if isinstance(message, dict):
            serialized.append(dict(message))
            continue
        serialized.append(
            {
                "content": getattr(message, "content", "") or "",
                "tool_name": getattr(message, "name", "") or "",
                "tool_call_id": getattr(message, "tool_call_id", "") or "",
            }
        )
    return serialized


def grounding_guard_result_for_hooks(
    pre_llm_result: PreLLMResult,
) -> Optional[Dict[str, Any]]:
    context = getattr(pre_llm_result, "mcp_context", None)
    if not context:
        return None
    result = getattr(context, "grounding_guard_result", None)
    if isinstance(result, dict):
        return dict(result)
    memory = getattr(context, "memory", None)
    if isinstance(memory, dict) and isinstance(
        memory.get("_grounding_guard_result"), dict
    ):
        return dict(memory["_grounding_guard_result"])
    return None


async def track_post_turn_hooks(
    *,
    hooks: List[PostTurnHookProtocol],
    hook_timeout_seconds: float,
    request: Request,
    tracker: Any,
    hook_payload: Optional[Dict[str, Any]],
    persistence_result: Dict[str, Any],
    persistence_status: str,
    mode: str,
) -> Dict[str, Any]:
    if not hooks or not hook_payload:
        return {"succeeded": 0, "failed": 0}

    payload = dict(hook_payload)
    payload["persistence_status"] = persistence_status
    payload["persistence_mode"] = mode
    payload["persistence_result"] = {
        "session_persisted": bool(
            (persistence_result or {}).get("session_persisted", False)
        ),
        "summary_updated": bool(
            (persistence_result or {}).get("summary_updated", False)
        ),
        "session_checkpoint_persisted": bool(
            (persistence_result or {}).get("session_checkpoint_persisted", False)
        ),
        "degraded_mode": bool(
            (persistence_result or {}).get("degraded_mode", mode == "essential")
        ),
        "errors": list((persistence_result or {}).get("errors", []) or []),
    }

    tracker.start_stage("post_turn_hooks")
    results = await asyncio.gather(
        *[
            run_post_turn_hook(
                hook=hook,
                payload=payload,
                request=request,
                timeout_seconds=hook_timeout_seconds,
            )
            for hook in hooks
        ],
        return_exceptions=True,
    )
    succeeded = sum(1 for ok in results if ok is True)
    failed = len(results) - succeeded
    tracker.end_stage(
        "post_turn_hooks", metadata={"succeeded": succeeded, "failed": failed}
    )
    return {"succeeded": succeeded, "failed": failed}


async def run_post_turn_hook(
    *,
    hook: PostTurnHookProtocol,
    payload: Dict[str, Any],
    request: Request,
    timeout_seconds: float,
) -> bool:
    hook_name = hook.__class__.__name__
    try:
        await asyncio.wait_for(
            hook.handle(
                event_name=payload.get("event_name", "turn_completed"),
                payload=dict(payload),
            ),
            timeout=timeout_seconds,
        )
        return True
    except Exception as e:
        logger.warning(
            f"Post-turn hook failed: {hook_name}: {e}",
            event="post_turn_hook_failed",
            hook=hook_name,
            business_id=request.business_id,
            session_id=request.session_id,
            request_id=request.request_id,
            error_type=type(e).__name__,
        )
        return False
