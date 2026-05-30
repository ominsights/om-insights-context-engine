"""Hydrate selected-record context from CE hot memory.

This step is deliberately narrow: Business Service owns the record packet and
hash, while CE stores or reloads that exact packet for same-session follow-ups.
The step must not infer record facts, document filters, or vertical semantics.
"""

from __future__ import annotations

import json
from typing import Any

from context_engine.memory.record_context.models import RecordContextMemoryEntry
from context_engine.memory.record_context.protocols import RecordContextMemoryStoreProtocol
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.protocols import PipelineStepProtocol, StepContract
from context_engine.scope import record_context_has_sources, request_scope_mode
from context_engine.scope.request_scope_mode import SCOPE_MODE_EMPTY_RECORD, SCOPE_MODE_RECORD


class RecordContextMemoryStep(PipelineStepProtocol):
    """Store or hydrate BS-owned selected-record context before prompt assembly."""

    name = "record_context_memory"
    contract = StepContract(
        name=name,
        requires=frozenset({"request", "tracker"}),
        provides=frozenset(),
        failure_policy="degrade",
        stage_name="context_loading",
    )

    def __init__(
        self,
        store: RecordContextMemoryStoreProtocol | None,
        *,
        enabled: bool = True,
        max_payload_chars: int = 60000,
    ) -> None:
        self.store = store
        self.enabled = bool(enabled)
        self.max_payload_chars = max(1000, int(max_payload_chars or 60000))

    def should_run(self, context: PipelineContext) -> bool:
        return True

    async def execute(self, context: PipelineContext) -> PipelineContext:
        request = context.request
        metadata = getattr(request, "metadata", None) or {}
        trace = {
            "status": "disabled" if not self.enabled else "not_applicable",
            "source": "none",
            "record_context_hash": _clean_text(metadata.get("record_context_hash")),
            "record_context_version": _clean_text(metadata.get("record_context_version")),
        }
        if not self.enabled or self.store is None:
            _skip_session_persistence_for_stored_scope_miss(request, metadata)
            context.record_context_memory = trace
            return context

        business_id = _clean_text(getattr(request, "business_id", None))
        session_id = _clean_text(getattr(request, "session_id", None))
        user_id = _clean_text(getattr(request, "user_id", None)) or None
        if not business_id or not session_id:
            _skip_session_persistence_for_stored_scope_miss(request, metadata)
            trace.update({"status": "missing_identity", "source": "none"})
            context.record_context_memory = trace
            return context

        mode = request_scope_mode(request)
        if mode not in {SCOPE_MODE_RECORD, SCOPE_MODE_EMPTY_RECORD}:
            self.store.clear(business_id=business_id, session_id=session_id, user_id=user_id)
            trace.update({"status": "cleared", "source": "scope_exit"})
            context.record_context_memory = trace
            return context

        record_scope = metadata.get("record_scope") if isinstance(metadata.get("record_scope"), dict) else {}
        if not record_scope:
            _skip_session_persistence_for_stored_scope_miss(request, metadata)
            trace.update({"status": "missing_record_scope", "source": "none"})
            context.record_context_memory = trace
            return context

        if record_context_has_sources(request):
            stored = self._store_request_context(
                request=request,
                business_id=business_id,
                user_id=user_id,
                session_id=session_id,
                record_scope=record_scope,
                metadata=metadata,
            )
            trace.update(stored)
            context.record_context_memory = trace
            return context

        loaded = self.store.load(business_id=business_id, session_id=session_id, user_id=user_id)
        if not loaded:
            _skip_session_persistence_for_stored_scope_miss(request, metadata)
            trace.update({"status": "miss", "source": "none"})
            context.record_context_memory = trace
            return context

        expected_hash = _clean_text(metadata.get("record_context_hash"))
        expected_version = _clean_text(metadata.get("record_context_version"))
        if not _entry_matches(
            entry=loaded,
            record_scope=record_scope,
            record_context_hash=expected_hash,
            record_context_version=expected_version,
        ):
            _skip_session_persistence_for_stored_scope_miss(request, metadata)
            trace.update({"status": "stale_or_mismatch", "source": "none"})
            context.record_context_memory = trace
            return context

        request.record_context = loaded.record_context
        trace.update(
            {
                "status": "hydrated",
                "source": "hot_session_memory",
                "record_context_age_seconds": max(0, _now_seconds() - int(loaded.stored_at or 0)),
            }
        )
        context.record_context_memory = trace
        return context

    def _store_request_context(
        self,
        *,
        request: Any,
        business_id: str,
        user_id: str | None,
        session_id: str,
        record_scope: dict[str, Any],
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        record_context = getattr(request, "record_context", None) or {}
        payload_size = len(json.dumps(record_context, default=str, ensure_ascii=False))
        if payload_size > self.max_payload_chars:
            return {"status": "too_large", "source": "request_payload", "record_context_payload_chars": payload_size}
        record_context_hash = _clean_text(metadata.get("record_context_hash"))
        record_context_version = _clean_text(metadata.get("record_context_version"))
        if not record_context_hash or not record_context_version:
            return {"status": "request_without_hash", "source": "request_payload"}
        self.store.save(
            RecordContextMemoryEntry.create(
                business_id=business_id,
                user_id=user_id,
                session_id=session_id,
                record_scope=record_scope,
                record_context_hash=record_context_hash,
                record_context_version=record_context_version,
                record_context=record_context,
            )
        )
        return {
            "status": "stored",
            "source": "request_payload",
            "record_context_payload_chars": payload_size,
        }


def _entry_matches(
    *,
    entry: RecordContextMemoryEntry,
    record_scope: dict[str, Any],
    record_context_hash: str | None,
    record_context_version: str | None,
) -> bool:
    if not record_context_hash or entry.record_context_hash != record_context_hash:
        return False
    if not record_context_version or entry.record_context_version != record_context_version:
        return False
    return _record_identity(entry.record_scope) == _record_identity(record_scope)


def _skip_session_persistence_for_stored_scope_miss(request: Any, metadata: dict[str, Any]) -> None:
    """Prevent degraded stored-scope attempts from entering CE chat memory."""

    if _clean_text(metadata.get("record_context_source")) != "stored_session_scope":
        return
    metadata["record_context_memory_skip_session_persistence"] = True
    try:
        request.metadata = metadata
    except Exception:
        return


def _record_identity(scope: dict[str, Any]) -> tuple[str | None, str | None, str | None]:
    return (
        _clean_text(scope.get("domain")) or None,
        _clean_text(scope.get("kind")) or None,
        _clean_text(scope.get("id")) or None,
    )


def _clean_text(value: Any) -> str:
    return str(value or "").strip()


def _now_seconds() -> int:
    from time import time

    return int(time())
