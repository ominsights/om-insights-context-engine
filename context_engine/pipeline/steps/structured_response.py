"""Structured extraction response step and tool-result parsing helpers."""

from __future__ import annotations

import json
from typing import Any, Sequence

from context_engine.models.context_strategy import ContextStrategyTrace
from context_engine.models.mcp_response import (
    CEResponseData,
    InternalResponseBundle,
    TokenUsageSummary,
    extract_source_refs,
    extract_tools_used,
)
from context_engine.models.phase_results import PreLLMResult
from context_engine.models.request import Request
from context_engine.pipeline.completion_metadata import build_completion_metadata
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.protocols import PipelineStepProtocol, StepContract
from context_engine.pipeline.response_builder import internal_tool_messages


class StructuredToolResultExtractor:
    """Extract structured JSON payloads from MCP tool messages."""

    @classmethod
    def from_tool_messages(
        cls,
        tool_messages: Sequence[Any],
        active_tools: Sequence[str],
    ) -> tuple[dict[str, Any], str | None, int]:
        message = cls.select_tool_message(tool_messages, active_tools)
        return cls.from_tool_message(message)

    @staticmethod
    def select_tool_message(
        tool_messages: Sequence[Any], active_tools: Sequence[str]
    ) -> Any:
        preferred = {str(tool).strip() for tool in active_tools if str(tool).strip()}
        for message in reversed(list(tool_messages or [])):
            name = str(getattr(message, "name", "") or "").strip()
            if preferred and name in preferred:
                return message
        return list(tool_messages or [])[-1] if tool_messages else None

    @classmethod
    def from_tool_message(cls, message: Any) -> tuple[dict[str, Any], str | None, int]:
        if message is None:
            return (
                cls.structured_failure("No structured extraction tool result"),
                None,
                0,
            )
        payload = cls.parse_tool_message_payload(getattr(message, "content", None))
        if not isinstance(payload, dict):
            return (
                cls.structured_failure(
                    "Structured extraction tool returned non-JSON output"
                ),
                None,
                0,
            )
        payload = cls.unwrap_tool_result_envelope(payload)
        if not isinstance(payload, dict):
            return (
                cls.structured_failure(
                    "Structured extraction tool returned non-JSON output"
                ),
                None,
                0,
            )
        if payload.get("success") is False:
            return (
                cls.structured_failure(
                    str(payload.get("error") or "Structured extraction tool failed")
                ),
                None,
                0,
            )

        data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
        model_name = data.get("model") or payload.get("model")
        tokens_used = cls.safe_int(
            payload.get("tokens_used") or data.get("tokens_used")
        )
        structured = data.get("structured_data")
        if not isinstance(structured, dict):
            response_text = data.get("response")
            try:
                structured = json.loads(str(response_text or "").strip())
            except (TypeError, json.JSONDecodeError):
                return (
                    cls.structured_failure(
                        "Structured extraction tool returned invalid JSON"
                    ),
                    model_name,
                    tokens_used,
                )
        if not isinstance(structured, dict):
            return (
                cls.structured_failure(
                    "Structured extraction tool returned a non-object JSON payload"
                ),
                model_name,
                tokens_used,
            )

        structured.setdefault("status", "completed")
        structured.setdefault("degradation_level", "none")
        structured.setdefault("degraded_reason", None)
        structured.setdefault("candidates", [])
        return structured, model_name, tokens_used

    @staticmethod
    def unwrap_tool_result_envelope(payload: dict[str, Any]) -> dict[str, Any]:
        """Return the original MCP gateway payload from CE's prompt-safe envelope."""

        if (
            "tool_name" not in payload
            or "status" not in payload
            or "data" not in payload
        ):
            return payload
        status = str(payload.get("status") or "").strip().lower()
        if status in {"error", "timeout", "empty"}:
            return {
                "success": False,
                "error": payload.get("summary") or f"Tool result status: {status}",
            }
        inner = payload.get("data")
        if isinstance(inner, dict):
            return inner
        return {
            "success": False,
            "error": "Structured tool envelope had no object data",
        }

    @staticmethod
    def parse_tool_message_payload(content: Any) -> Any:
        if isinstance(content, (dict, list)):
            return content
        try:
            return json.loads(str(content or "").strip())
        except (TypeError, json.JSONDecodeError):
            return None

    @staticmethod
    def structured_failure(reason: str) -> dict[str, Any]:
        return {
            "status": "failed",
            "degradation_level": "full",
            "degraded_reason": reason,
            "candidates": [],
        }

    @staticmethod
    def safe_int(value: Any) -> int:
        try:
            return max(0, int(value or 0))
        except (TypeError, ValueError):
            return 0


class StructuredResponseStep(PipelineStepProtocol):
    """Return raw structured tool output for a structured extraction recipe."""

    name = "structured_response"
    contract = StepContract(
        name=name,
        requires=frozenset({"request", "pre_llm_result", "tracker"}),
        provides=frozenset({"response_bundle"}),
    )

    def should_run(self, context: PipelineContext) -> bool:
        return context.response_bundle is None and context.pre_llm_result is not None

    async def execute(self, context: PipelineContext) -> PipelineContext:
        tool_messages = internal_tool_messages(context.pre_llm_result)
        public = build_structured_response(
            request=context.request,
            tracker=context.tracker,
            pre_llm_result=context.pre_llm_result,
            tool_messages=tool_messages,
        )
        context.tracker.complete(
            response=public.response,
            status="success",
            metadata=build_completion_metadata(context, extra={
                "response_mode": public.response_mode,
                "structured_extraction": True,
            }),
        )
        context.response_bundle = InternalResponseBundle(
            public=public,
            tool_messages=tool_messages,
            grounding_guard_result=None,
        )
        return context


def build_structured_response(
    *,
    request: Request,
    tracker: Any,
    pre_llm_result: PreLLMResult,
    tool_messages: Sequence[Any],
) -> CEResponseData:
    active_tools = list(getattr(request, "active_tools", None) or [])
    structured_data, model_name, tokens_used = (
        StructuredToolResultExtractor.from_tool_messages(
            tool_messages,
            active_tools,
        )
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
