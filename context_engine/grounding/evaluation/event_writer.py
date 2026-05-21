"""Post-turn hook that records versioned grounding eval events."""

from datetime import datetime, timezone
from typing import Any, Dict, Optional

from context_engine.grounding.evaluation.models import EvalEvent
from context_engine.grounding.evaluation.protocols import EvalEventStoreProtocol
from context_engine.grounding.models import GroundingGuardResult
from context_engine.pipeline.executors.post_llm.protocols import PostTurnHookProtocol
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine.eval")


class EvalEventWriter(PostTurnHookProtocol):
    """Builds bounded eval.v1 events from post-turn hook payloads."""

    def __init__(
        self,
        event_store: EvalEventStoreProtocol,
        enabled: bool = True,
        max_answer_chars: int = 12000,
        max_evidence_excerpt_chars: int = 500,
    ):
        self.event_store = event_store
        self.enabled = bool(enabled)
        answer_limit = 12000 if max_answer_chars is None else int(max_answer_chars)
        evidence_limit = (
            500
            if max_evidence_excerpt_chars is None
            else int(max_evidence_excerpt_chars)
        )
        self.max_answer_chars = max(0, answer_limit)
        self.max_evidence_excerpt_chars = max(0, evidence_limit)

    async def handle(self, *, event_name: str, payload: Dict[str, Any]) -> None:
        """Handle turn_completed and cache_hit_served events. Always fail open."""
        if not self.enabled:
            return
        try:
            if event_name not in {"turn_completed", "cache_hit_served"}:
                return
            event = self._build_event(event_name=event_name, payload=payload or {})
            await self.event_store.write_event(event)
        except Exception as e:
            logger.warning(
                f"Eval event writer failed open: {e}",
                event="eval_event_writer_failed",
                event_name=event_name,
                request_id=(payload or {}).get("request_id"),
                business_id=(payload or {}).get("business_id"),
                session_id=(payload or {}).get("session_id"),
                error_type=type(e).__name__,
            )

    def _build_event(self, *, event_name: str, payload: Dict[str, Any]) -> EvalEvent:
        context_strategy = dict(payload.get("context_strategy") or {})
        actual = dict(context_strategy.get("actual") or {})
        tool_results = list(payload.get("tool_results") or [])
        tool_stage = dict(payload.get("tool_stage") or {})
        guard_result = self._guard_result(payload.get("grounding_guard_result"), actual)
        filters = dict(payload.get("filters") or {})
        return EvalEvent(
            event_name=event_name,  # type: ignore[arg-type]
            grounding_type="structural",
            request_id=payload.get("request_id"),
            trace_id=payload.get("trace_id"),
            business_id=payload.get("business_id"),
            session_id=payload.get("session_id"),
            conversation_id=payload.get("conversation_id"),
            user_id=payload.get("user_id"),
            request_scope={
                "business_id": payload.get("business_id"),
                "session_id": payload.get("session_id"),
                "project_id": filters.get("project_id"),
                "document_id": filters.get("document_id"),
                "document_ids": filters.get("document_ids"),
                "filters": filters,
            },
            query_type=payload.get("query_type") or actual.get("query_type"),
            response_mode=payload.get("response_mode"),
            document_scoped=bool(payload.get("document_scoped", False)),
            document_ids=self._string_list(payload.get("document_ids")),
            document_filenames=self._string_list(payload.get("document_filenames")),
            cache_tier=payload.get("cache_tier") or actual.get("cache_tier"),
            guard_result=guard_result,
            context_strategy_actual=actual,
            evidence_counts={
                "tool_result_count": int(
                    payload.get("tool_result_count")
                    or actual.get("tool_result_count")
                    or len(tool_results)
                ),
                "usable_evidence_count": int(
                    (guard_result.observed_checks or {})
                    .get("zero_evidence", {})
                    .get("usable_evidence_count", 0)
                    if guard_result
                    else 0
                ),
            },
            tools={
                "active_tools": list(payload.get("active_tools") or []),
                "selected_tools": list(tool_stage.get("selected_tools") or []),
                "auto_inserted_tools": list(
                    tool_stage.get("auto_inserted_tools") or []
                ),
                "executed_tools": self._tool_names(tool_results),
                "empty_tools": list(tool_stage.get("tools_empty_result") or []),
                "selection_source": tool_stage.get("tool_selection_source", "none"),
                "retrieval_recovery_used": bool(
                    tool_stage.get("retrieval_recovery_used", False)
                ),
            },
            kb_entry_ids=self._string_list(payload.get("kb_entry_ids")),
            kb_refinement={
                "triggered": bool(payload.get("kb_refinement_triggered", False)),
                "accepted": bool(payload.get("kb_refinement_accepted", False)),
            },
            token_usage=dict(
                payload.get("token_usage_by_pass") or payload.get("token_usage") or {}
            ),
            persistence={
                "status": payload.get("persistence_status"),
                "mode": payload.get("persistence_mode"),
                "result": dict(payload.get("persistence_result") or {}),
            },
            answer_text=self._bounded_text(
                payload.get("response_text"), self.max_answer_chars
            ),
            evidence_excerpt=self._evidence_excerpt(
                tool_results, max_chars=self.max_evidence_excerpt_chars
            ),
            created_at=datetime.now(timezone.utc),
        )

    @staticmethod
    def _guard_result(
        explicit: Any, actual: Dict[str, Any]
    ) -> Optional[GroundingGuardResult]:
        if isinstance(explicit, GroundingGuardResult):
            return explicit
        if isinstance(explicit, dict):
            try:
                return GroundingGuardResult(**explicit)
            except Exception:
                pass
        required = (
            "grounding_mode",
            "grounding_passed",
            "grounding_action",
            "grounding_reason",
            "guard_schema_version",
        )
        if all(actual.get(key) is not None for key in required):
            try:
                return GroundingGuardResult(
                    grounding_mode=actual.get("grounding_mode"),
                    grounding_passed=actual.get("grounding_passed"),
                    grounding_action=actual.get("grounding_action"),
                    grounding_reason=actual.get("grounding_reason"),
                    guard_schema_version=actual.get("guard_schema_version"),
                )
            except Exception:
                return None
        return None

    @staticmethod
    def _tool_names(tool_results: list[Any]) -> list[str]:
        seen = set()
        names = []
        for item in tool_results:
            name = ""
            if isinstance(item, dict):
                name = str(
                    item.get("tool_name") or item.get("name") or item.get("tool") or ""
                ).strip()
            else:
                name = str(getattr(item, "name", "") or "").strip()
            if name and name not in seen:
                seen.add(name)
                names.append(name)
        return names

    @staticmethod
    def _string_list(value: Any) -> list[str]:
        values = (
            value if isinstance(value, list) else [value] if value is not None else []
        )
        seen = set()
        clean = []
        for item in values:
            text = str(item).strip()
            if text and text not in seen:
                seen.add(text)
                clean.append(text)
        return clean

    @staticmethod
    def _evidence_excerpt(
        tool_results: list[Any], max_chars: int = 500
    ) -> Optional[str]:
        if max_chars <= 0:
            return None
        parts = []
        for item in tool_results:
            if isinstance(item, dict):
                content = item.get("content") or item.get("data") or ""
            else:
                content = getattr(item, "content", "") or ""
            if content:
                parts.append(str(content))
            if sum(len(part) for part in parts) >= max_chars:
                break
        excerpt = "\n\n".join(parts).strip()
        return excerpt[:max_chars] if excerpt else None

    @staticmethod
    def _bounded_text(value: Any, max_chars: int) -> Optional[str]:
        if max_chars <= 0:
            return None
        if value is None:
            return None
        text = str(value)
        if not text:
            return ""
        return text[:max_chars]
