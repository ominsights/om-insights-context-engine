"""Redis-backed selected-record context memory.

The store keeps exactly one active record packet per session. That is enough
for same-record follow-ups and avoids a cross-record cache inside CE. Matching
by hash/version/record identity still happens in the Pre-LLM step before any
stored payload becomes prompt-visible.
"""

from __future__ import annotations

import json

from context_engine.memory.record_context.inmemory_store import InMemoryRecordContextMemoryStore
from context_engine.memory.record_context.models import RecordContextMemoryEntry
from context_engine.memory.record_context.protocols import RecordContextMemoryStoreProtocol
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine.record-context-memory")


class RedisRecordContextMemoryStore(RecordContextMemoryStoreProtocol):
    """Redis hash store with in-memory fallback on transient Redis errors."""

    def __init__(
        self,
        redis_client,
        *,
        ttl_seconds: int = 60 * 60 * 24,
        key_prefix: str = "ctxeng",
    ) -> None:
        self.redis_client = redis_client
        self.ttl_seconds = max(1, int(ttl_seconds or 1))
        self.key_prefix = key_prefix
        self._fallback = InMemoryRecordContextMemoryStore(ttl_seconds=self.ttl_seconds)

    def save(self, entry: RecordContextMemoryEntry) -> None:
        self._fallback.save(entry)
        try:
            key = self._key(entry.business_id, entry.session_id, entry.user_id)
            payload = json.dumps(entry.to_dict(), ensure_ascii=False, separators=(",", ":"), default=str)
            pipe = self.redis_client.pipeline()
            pipe.hset(key, mapping={"entry": payload})
            pipe.expire(key, self.ttl_seconds)
            pipe.execute()
        except Exception as exc:  # pragma: no cover - exercised by integration/runtime
            logger.warning(
                "Selected-record memory Redis save failed; using in-memory fallback",
                error=str(exc),
            )

    def load(
        self,
        *,
        business_id: str,
        session_id: str,
        user_id: str | None = None,
    ) -> RecordContextMemoryEntry | None:
        try:
            key = self._key(business_id, session_id, user_id)
            raw_mapping = self.redis_client.hgetall(key) or {}
            raw_entry = raw_mapping.get("entry") or raw_mapping.get(b"entry")
            if isinstance(raw_entry, bytes):
                raw_entry = raw_entry.decode("utf-8")
            if isinstance(raw_entry, str) and raw_entry:
                entry = RecordContextMemoryEntry.from_dict(json.loads(raw_entry))
                if entry:
                    self._fallback.save(entry)
                    return entry
        except Exception as exc:  # pragma: no cover - exercised by integration/runtime
            logger.warning(
                "Selected-record memory Redis load failed; using in-memory fallback",
                error=str(exc),
            )
        return self._fallback.load(business_id=business_id, session_id=session_id, user_id=user_id)

    def clear(
        self,
        *,
        business_id: str,
        session_id: str,
        user_id: str | None = None,
    ) -> None:
        self._fallback.clear(business_id=business_id, session_id=session_id, user_id=user_id)
        try:
            self.redis_client.delete(self._key(business_id, session_id, user_id))
        except Exception as exc:  # pragma: no cover - exercised by integration/runtime
            logger.warning(
                "Selected-record memory Redis clear failed",
                error=str(exc),
            )

    def _key(self, business_id: str, session_id: str, user_id: str | None) -> str:
        user_part = str(user_id or "")
        tag = f"{{{business_id}:{user_part}:{session_id}}}" if user_part else f"{{{business_id}:{session_id}}}"
        return f"{self.key_prefix}:recordctx:{tag}"

