"""Protocols for selected-record working-memory stores."""

from __future__ import annotations

from typing import Protocol

from context_engine.memory.record_context.models import RecordContextMemoryEntry


class RecordContextMemoryStoreProtocol(Protocol):
    """Storage boundary for one active selected-record context per session."""

    def save(self, entry: RecordContextMemoryEntry) -> None:
        """Persist the active selected-record packet for a session."""

    def load(
        self,
        *,
        business_id: str,
        session_id: str,
        user_id: str | None = None,
    ) -> RecordContextMemoryEntry | None:
        """Load the active selected-record packet for a session, if still fresh."""

    def clear(
        self,
        *,
        business_id: str,
        session_id: str,
        user_id: str | None = None,
    ) -> None:
        """Clear the active selected-record packet for a session."""

