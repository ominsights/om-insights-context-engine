"""Response shaping helpers for structured extraction."""

from __future__ import annotations

import json
from typing import Any, Sequence

from context_engine.models.context_strategy import ContextStrategyTrace
from context_engine.models.mcp_response import (
    CEResponseData,
    TokenUsageSummary,
    extract_source_refs,
    extract_tools_used,
)
from context_engine.models.phase_results import PreLLMResult
from context_engine.models.request import Request
from context_engine.pipeline.recipes.structured_extraction.result_extractor import StructuredToolResultExtractor


def is_raw_structured_extraction(request: Request) -> bool:
    metadata = getattr(request, "metadata", None) or {}
    return (
        str(getattr(request, "response_mode", "") or "").strip().lower() == "raw_json"
        and str(metadata.get("operation") or "").strip().lower() == "structured_extraction"
    )


def build_structured_passthrough_response(
    *,
    request: Request,
    tracker: Any,
    pre_llm_result: PreLLMResult,
    tool_messages: Sequence[Any],
) -> CEResponseData:
    active_tools = list(getattr(request, "active_tools", None) or [])
    structured_data, model_name, tokens_used = StructuredToolResultExtractor.from_tool_messages(
        tool_messages,
        active_tools,
    )
    response_text = json.dumps(structured_data, ensure_ascii=False, default=str)
    context_strategy = getattr(pre_llm_result.mcp_context, "context_strategy", None)
    if model_name and context_strategy and hasattr(context_strategy, "mark_actual"):
        context_strategy.mark_actual(llm_model_label=model_name)

    return CEResponseData(
        request_id=getattr(request, "request_id", None),
        trace_id=getattr(getattr(tracker, "context", None), "trace_id", None),
        response=response_text,
        response_mode="raw_json",
        structured_data=structured_data,
        tools_used=extract_tools_used(tool_messages, preferred_tools=active_tools),
        sources=extract_source_refs(tool_messages),
        token_usage=TokenUsageSummary(pass1_output=tokens_used, total=tokens_used),
        context_strategy=_strategy_to_dict(context_strategy),
        execution_warnings=[
            w.model_dump()
            for w in getattr(tracker, "warnings", [])
            if getattr(w, "severity", "warning") != "info"
        ],
        debug_logs=pre_llm_result.debug_logs if request.debug else [],
    )


def _strategy_to_dict(strategy: Any) -> dict[str, Any]:
    if hasattr(strategy, "to_response_dict"):
        return strategy.to_response_dict()
    if hasattr(strategy, "model_dump"):
        return strategy.model_dump()
    return ContextStrategyTrace().to_response_dict()
