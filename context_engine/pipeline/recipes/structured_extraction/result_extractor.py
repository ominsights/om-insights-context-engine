"""Tool-result parsing for structured extraction."""

from __future__ import annotations

import json
from typing import Any, Sequence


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
    def select_tool_message(tool_messages: Sequence[Any], active_tools: Sequence[str]) -> Any:
        preferred = {str(tool).strip() for tool in active_tools if str(tool).strip()}
        for message in reversed(list(tool_messages or [])):
            name = str(getattr(message, "name", "") or "").strip()
            if preferred and name in preferred:
                return message
        return list(tool_messages or [])[-1] if tool_messages else None

    @classmethod
    def from_tool_message(cls, message: Any) -> tuple[dict[str, Any], str | None, int]:
        if message is None:
            return cls.structured_failure("No structured extraction tool result"), None, 0
        payload = cls.parse_tool_message_payload(getattr(message, "content", None))
        if not isinstance(payload, dict):
            return cls.structured_failure("Structured extraction tool returned non-JSON output"), None, 0
        payload = cls.unwrap_tool_result_envelope(payload)
        if not isinstance(payload, dict):
            return cls.structured_failure("Structured extraction tool returned non-JSON output"), None, 0
        if payload.get("success") is False:
            return cls.structured_failure(str(payload.get("error") or "Structured extraction tool failed")), None, 0

        data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
        model_name = data.get("model") or payload.get("model")
        tokens_used = cls.safe_int(payload.get("tokens_used") or data.get("tokens_used"))
        structured = data.get("structured_data")
        if not isinstance(structured, dict):
            response_text = data.get("response")
            try:
                structured = json.loads(str(response_text or "").strip())
            except (TypeError, json.JSONDecodeError):
                return cls.structured_failure("Structured extraction tool returned invalid JSON"), model_name, tokens_used
        if not isinstance(structured, dict):
            return cls.structured_failure("Structured extraction tool returned a non-object JSON payload"), model_name, tokens_used

        structured.setdefault("status", "completed")
        structured.setdefault("degradation_level", "none")
        structured.setdefault("degraded_reason", None)
        structured.setdefault("candidates", [])
        return structured, model_name, tokens_used

    @staticmethod
    def unwrap_tool_result_envelope(payload: dict[str, Any]) -> dict[str, Any]:
        """Return the original MCP gateway payload from CE's prompt-safe envelope."""

        if "tool_name" not in payload or "status" not in payload or "data" not in payload:
            return payload
        status = str(payload.get("status") or "").strip().lower()
        if status in {"error", "timeout", "empty"}:
            return {"success": False, "error": payload.get("summary") or f"Tool result status: {status}"}
        inner = payload.get("data")
        if isinstance(inner, dict):
            return inner
        return {"success": False, "error": "Structured tool envelope had no object data"}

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
