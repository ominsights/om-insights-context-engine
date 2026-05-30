"""In-memory selected-record context store for local/dev fallback."""

from __future__ import annotations

from time import time

from context_engine.memory.record_context.models import RecordContextMemoryEntry
from context_engine.memory.record_context.protocols import RecordContextMemoryStoreProtocol


class InMemoryRecordContextMemoryStore(RecordContextMemoryStoreProtocol):
    """Small TTL store used when Redis is unavailable or disabled."""

    def __init__(self, *, ttl_seconds: int = 60 * 60 * 24) -> None:
        self.ttl_seconds = max(1, int(ttl_seconds or 1))
        self._entries: dict[tuple[str, str, str], RecordContextMemoryEntry] = {}

    def save(self, entry: RecordContextMemoryEntry) -> None:
        self._entries[self._key(entry.business_id, entry.session_id, entry.user_id)] = entry

    def load(
        self,
        *,
        business_id: str,
        session_id: str,
        user_id: str | None = None,
    ) -> RecordContextMemoryEntry | None:
        key = self._key(business_id, session_id, user_id)
        entry = self._entries.get(key)
        if not entry:
            return None
        if int(time()) - int(entry.stored_at or 0) > self.ttl_seconds:
            self._entries.pop(key, None)
            return None
        return entry

    def clear(
        self,
        *,
        business_id: str,
        session_id: str,
        user_id: str | None = None,
    ) -> None:
        self._entries.pop(self._key(business_id, session_id, user_id), None)

    @staticmethod
    def _key(business_id: str, session_id: str, user_id: str | None) -> tuple[str, str, str]:
        return (str(business_id or ""), str(user_id or ""), str(session_id or ""))

