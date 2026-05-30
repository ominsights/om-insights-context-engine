"""Models for selected-record working memory.

This package stores the exact BS-provided record packet for same-session
follow-ups. It is not a conversation summary, not a product-state store, and
not a place for CE to learn vertical-specific record facts.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import time
from typing import Any


@dataclass(frozen=True)
class RecordContextMemoryEntry:
    """One active selected-record snapshot for a CE session."""

    business_id: str
    user_id: str | None
    session_id: str
    record_scope: dict[str, Any]
    record_context_hash: str
    record_context_version: str
    record_context: dict[str, Any]
    stored_at: int

    @classmethod
    def create(
        cls,
        *,
        business_id: str,
        user_id: str | None,
        session_id: str,
        record_scope: dict[str, Any],
        record_context_hash: str,
        record_context_version: str,
        record_context: dict[str, Any],
    ) -> "RecordContextMemoryEntry":
        return cls(
            business_id=business_id,
            user_id=user_id,
            session_id=session_id,
            record_scope=dict(record_scope or {}),
            record_context_hash=record_context_hash,
            record_context_version=record_context_version,
            record_context=dict(record_context or {}),
            stored_at=int(time()),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "business_id": self.business_id,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "record_scope": self.record_scope,
            "record_context_hash": self.record_context_hash,
            "record_context_version": self.record_context_version,
            "record_context": self.record_context,
            "stored_at": self.stored_at,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RecordContextMemoryEntry | None":
        try:
            return cls(
                business_id=str(payload.get("business_id") or "").strip(),
                user_id=str(payload.get("user_id") or "").strip() or None,
                session_id=str(payload.get("session_id") or "").strip(),
                record_scope=payload.get("record_scope") if isinstance(payload.get("record_scope"), dict) else {},
                record_context_hash=str(payload.get("record_context_hash") or "").strip(),
                record_context_version=str(payload.get("record_context_version") or "").strip(),
                record_context=payload.get("record_context") if isinstance(payload.get("record_context"), dict) else {},
                stored_at=int(payload.get("stored_at") or 0),
            )
        except (TypeError, ValueError):
            return None

