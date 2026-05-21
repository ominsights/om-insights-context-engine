"""Observe-only post-turn learning hook."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List

from langchain_core.messages import HumanMessage, SystemMessage

from context_engine.adapters.business_service.protocols import LearningObservationClientProtocol
from context_engine.pipeline.executors.post_llm.protocols import PostTurnHookProtocol
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine.learning")

_ALLOWED_SCOPES = {"session", "user", "business_candidate"}
_ALLOWED_TYPES = {
    "preference",
    "work_style",
    "durable_fact",
    "recurring_instruction",
    "decision",
    "open_task",
}
_ALLOWED_SOURCE_TYPES = {
    "user_explicit",
    "repeated_behavior",
    "tool_evidence",
    "assistant_claim",
}
_SYSTEM_PROMPT = (
    "You extract observe-only learning candidates from one completed AI-assistant turn. "
    "Return JSON only. Do not create policy, memory, or knowledge-base entries. "
    "Only extract durable, future-useful signals. Be conservative. "
    "Treat assistant-only statements as observations, not truth. "
    "Use business_candidate only for repeated behavior or source-backed patterns, not a single preference."
)


class PostTurnLearningHook(PostTurnHookProtocol):
    """Extract bounded learning candidates after the response and send them to BS."""

    def __init__(
        self,
        *,
        learning_client: LearningObservationClientProtocol,
        llm_model: Any,
        enabled: bool = False,
        mode: str = "observe",
        timeout_seconds: float = 3.0,
        max_input_chars: int = 8000,
        max_candidates: int = 8,
    ) -> None:
        self.learning_client = learning_client
        self.llm_model = llm_model
        self.enabled = self._coerce_bool(enabled)
        self.mode = str(mode or "observe").strip().lower()
        self.timeout_seconds = max(0.1, float(timeout_seconds or 3.0))
        self.max_input_chars = max(1000, int(max_input_chars or 8000))
        self.max_candidates = max(1, min(int(max_candidates or 8), 20))

    async def handle(self, *, event_name: str, payload: Dict[str, Any]) -> None:
        """Extract and record learning observations. Always fail open."""
        payload = dict(payload or {})
        if not self._should_run(event_name=event_name, payload=payload):
            return

        business_id = str(payload.get("business_id") or "").strip()
        try:
            candidates = await self._extract_candidates(payload)
            if not candidates:
                return
            await self.learning_client.record_learning_observations(
                business_id=business_id,
                payload=self._build_ingest_payload(payload=payload, candidates=candidates),
                timeout=self.timeout_seconds,
            )
        except Exception as exc:
            logger.warning(
                "Post-turn learning hook failed open",
                event="post_turn_learning_failed",
                business_id=business_id,
                request_id=payload.get("request_id"),
                session_id=payload.get("session_id"),
                error_type=exc.__class__.__name__,
            )

    def _should_run(self, *, event_name: str, payload: Dict[str, Any]) -> bool:
        if not self.enabled or self.mode != "observe":
            return False
        if event_name != "turn_completed":
            return False
        if self._is_cache_hit(payload):
            return False
        if not str(payload.get("business_id") or "").strip():
            return False
        if not str(payload.get("user_id") or "").strip():
            return False
        return True

    async def _extract_candidates(self, payload: Dict[str, Any]) -> List[Dict[str, Any]]:
        input_payload = self._learning_input(payload)
        messages = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=json.dumps(input_payload, ensure_ascii=True)),
        ]
        response = await asyncio.wait_for(self._invoke_llm(messages), timeout=self.timeout_seconds)
        content = getattr(response, "content", response)
        parsed = content if isinstance(content, dict) else json.loads(self._strict_json_text(str(content or "")))
        raw_candidates = parsed.get("candidates") if isinstance(parsed, dict) else None
        return self._normalize_candidates(raw_candidates, payload)

    def _learning_input(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        tool_results = self._bounded_tool_results(payload.get("tool_results") or [])
        input_payload = {
            "request": {
                "query": payload.get("query"),
                "response_text": payload.get("response_text"),
                "request_id": payload.get("request_id"),
                "session_id": payload.get("session_id"),
                "conversation_id": payload.get("conversation_id"),
                "user_id": payload.get("user_id"),
                "document_ids": self._string_list(payload.get("document_ids"), max_items=10, max_chars=160),
                "document_filenames": self._string_list(
                    payload.get("document_filenames"), max_items=10, max_chars=200
                ),
                "active_tools": self._string_list(payload.get("active_tools"), max_items=10, max_chars=120),
                "query_type": payload.get("query_type"),
            },
            "tool_stage": payload.get("tool_stage") or {},
            "kb_entry_ids": payload.get("kb_entry_ids") or [],
            "tool_results": tool_results,
            "output_schema": {
                "candidates": (
                    "array of objects: scope, type, text, confidence, source_type, "
                    "evidence{document_ids,document_filenames,source_refs}; status is observed"
                )
            },
            "rules": [
                "Do not infer a business-wide rule from one user statement.",
                "Prefer no candidate over a vague candidate.",
                "Keep exact numbers, dates, amounts, names, document refs, and tasks.",
                f"Return at most {self.max_candidates} candidates.",
            ],
        }
        text = json.dumps(input_payload, ensure_ascii=True)
        if len(text) <= self.max_input_chars:
            return input_payload
        input_payload["tool_results"] = []
        text = json.dumps(input_payload, ensure_ascii=True)
        if len(text) <= self.max_input_chars:
            return input_payload
        request_payload = input_payload["request"]
        request_payload["response_text"] = str(payload.get("response_text") or "")[
            : max(400, self.max_input_chars // 4)
        ]
        request_payload["query"] = str(payload.get("query") or "")[: max(200, self.max_input_chars // 5)]
        input_payload["tool_stage"] = {}
        text = json.dumps(input_payload, ensure_ascii=True)
        if len(text) <= self.max_input_chars:
            return input_payload
        request_payload["response_text"] = str(request_payload.get("response_text") or "")[:400]
        request_payload["query"] = str(request_payload.get("query") or "")[:200]
        request_payload["document_ids"] = []
        request_payload["document_filenames"] = []
        request_payload["active_tools"] = []
        text = json.dumps(input_payload, ensure_ascii=True)
        if len(text) <= self.max_input_chars:
            return input_payload
        return {
            "request": {
                "query": str(payload.get("query") or "")[:120],
                "response_text": str(payload.get("response_text") or "")[:300],
                "request_id": payload.get("request_id"),
                "session_id": payload.get("session_id"),
                "conversation_id": payload.get("conversation_id"),
                "user_id": payload.get("user_id"),
            },
            "tool_stage": {},
            "kb_entry_ids": [],
            "tool_results": [],
            "output_schema": input_payload["output_schema"],
            "rules": input_payload["rules"][-2:],
        }

    def _bounded_tool_results(self, tool_results: List[Any]) -> List[Dict[str, Any]]:
        bounded: List[Dict[str, Any]] = []
        remaining = max(1000, self.max_input_chars // 3)
        for item in tool_results[:5]:
            if isinstance(item, dict):
                name = item.get("tool_name") or item.get("name") or item.get("tool") or ""
                content = item.get("content") or item.get("data") or ""
            else:
                name = getattr(item, "name", "") or ""
                content = getattr(item, "content", "") or ""
            text = str(content or "")
            if not text:
                continue
            excerpt = text[:remaining]
            bounded.append({"tool_name": str(name), "content": excerpt})
            remaining -= len(excerpt)
            if remaining <= 0:
                break
        return bounded

    def _normalize_candidates(self, raw: Any, payload: Dict[str, Any]) -> List[Dict[str, Any]]:
        if not isinstance(raw, list):
            return []
        normalized: List[Dict[str, Any]] = []
        seen: set[tuple[str, str, str, str]] = set()
        for item in raw:
            if not isinstance(item, dict):
                continue
            scope = str(item.get("scope") or "").strip()
            candidate_type = str(item.get("type") or "").strip()
            source_type = str(item.get("source_type") or "").strip()
            text = " ".join(str(item.get("text") or "").split())
            if (
                scope not in _ALLOWED_SCOPES
                or candidate_type not in _ALLOWED_TYPES
                or source_type not in _ALLOWED_SOURCE_TYPES
                or len(text) < 3
            ):
                continue
            evidence = self._evidence(item.get("evidence"), payload)
            candidate = {
                "scope": scope,
                "type": candidate_type,
                "text": text[:1000],
                "confidence": self._confidence(item.get("confidence")),
                "source_type": source_type,
                "evidence": evidence,
                "status": "observed",
            }
            key = (scope, candidate_type, source_type, candidate["text"].casefold())
            if key in seen:
                continue
            seen.add(key)
            normalized.append(candidate)
            if len(normalized) >= self.max_candidates:
                break
        return normalized

    def _evidence(self, raw: Any, payload: Dict[str, Any]) -> Dict[str, Any]:
        data = raw if isinstance(raw, dict) else {}
        return {
            "request_id": payload.get("request_id"),
            "trace_id": payload.get("trace_id"),
            "session_id": payload.get("session_id"),
            "conversation_id": payload.get("conversation_id"),
            "user_id": payload.get("user_id"),
            "document_ids": self._string_list(
                data.get("document_ids") or payload.get("document_ids"), max_items=10, max_chars=160
            ),
            "document_filenames": self._string_list(
                data.get("document_filenames") or payload.get("document_filenames"),
                max_items=10,
                max_chars=200,
            ),
            "source_refs": self._string_list(data.get("source_refs"), max_items=10, max_chars=200),
        }

    @staticmethod
    def _build_ingest_payload(*, payload: Dict[str, Any], candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "request_id": payload.get("request_id"),
            "trace_id": payload.get("trace_id"),
            "session_id": payload.get("session_id"),
            "conversation_id": payload.get("conversation_id"),
            "user_id": payload.get("user_id"),
            "source": "context_engine.post_turn_learning",
            "mode": "observe",
            "candidates": candidates,
        }

    @staticmethod
    async def _invoke_llm_static(llm_model: Any, messages: List[Any]) -> Any:
        if hasattr(llm_model, "ainvoke"):
            return await llm_model.ainvoke(messages)
        return await asyncio.to_thread(llm_model.invoke, messages)

    async def _invoke_llm(self, messages: List[Any]) -> Any:
        return await self._invoke_llm_static(self.llm_model, messages)

    @staticmethod
    def _strict_json_text(content: str) -> str:
        text = str(content or "").strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:]
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end >= start:
            return text[start : end + 1]
        return text

    @staticmethod
    def _confidence(value: Any) -> float:
        try:
            return max(0.0, min(float(value), 1.0))
        except (TypeError, ValueError):
            return 0.5

    @staticmethod
    def _string_list(value: Any, *, max_items: int = 20, max_chars: int = 200) -> List[str]:
        values = value if isinstance(value, list) else [value] if value is not None else []
        seen: set[str] = set()
        clean: List[str] = []
        for item in values:
            text = str(item or "").strip()[:max_chars]
            if text and text not in seen:
                seen.add(text)
                clean.append(text)
            if len(clean) >= max_items:
                break
        return clean

    @staticmethod
    def _coerce_bool(value: Any) -> bool:
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)

    @staticmethod
    def _is_cache_hit(payload: Dict[str, Any]) -> bool:
        if payload.get("cache_tier"):
            return True
        context_strategy = payload.get("context_strategy") or {}
        actual = context_strategy.get("actual") if isinstance(context_strategy, dict) else {}
        if isinstance(actual, dict) and actual.get("cache_tier"):
            return True
        return bool(payload.get("cache_hit"))
