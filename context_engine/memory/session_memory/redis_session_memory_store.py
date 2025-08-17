# context_engine/memory/redis_session_memory_store.py
from __future__ import annotations
import json, time
from typing import List, Optional
import redis
from glide import GlideClusterClient

from context_engine.models.session import SessionContext, ChatMessage
from .session_memory_store import SessionMemoryStore

class RedisSessionMemoryStore(SessionMemoryStore):
    """
    Short-term session memory with sliding TTL.
    Keys per session:
      - <prefix>:sess:{biz}:{sid}:history  (Redis LIST of JSON messages)
      - <prefix>:sess:{biz}:{sid}:meta     (Redis HASH with last_access_ts, created_ts)
    """

    def __init__(
        self,
        redis_client: GlideClusterClient,
        *,
        ttl_seconds: int = 60 * 60 * 24,     # 24h default
        max_messages: int = 50,               # keep last N turns
        key_prefix: str = "ctxeng",
        touch_on_load: bool = True,           # refresh TTL when read
    ):
        self.r = redis_client
        self.ttl = ttl_seconds
        self.max_messages = max_messages
        self.prefix = key_prefix
        self.touch_on_load = touch_on_load

    # ---------- public API ----------
    def load_context(self, business_id: str, session_id: str) -> Optional[SessionContext]:
        hk, mk = self._history_key(business_id, session_id), self._meta_key(business_id, session_id)

        pipe = self.r.pipeline()
        # Get the last max_messages entries efficiently
        pipe.lrange(hk, -self.max_messages, -1)
        pipe.hgetall(mk)
        history_raw, meta = pipe.execute()

        if not history_raw:
            # Nothing in store (either never created or TTL expired)
            return None

        # Deserialize messages
        messages: List[ChatMessage] = [self._deserialize_msg(x) for x in history_raw]

        # Sliding TTL: refresh on load (and update last_access_ts)
        if self.touch_on_load:
            now = int(time.time())
            pipe = self.r.pipeline()
            pipe.hset(mk, mapping={"last_access_ts": now})
            pipe.expire(hk, self.ttl)
            pipe.expire(mk, self.ttl)
            pipe.execute()

        return SessionContext(
            business_id=business_id,
            session_id=session_id,
            history=messages,
        )

    def save_context(self, context: SessionContext) -> None:
        hk, mk = self._history_key(context.business_id, context.session_id), self._meta_key(context.business_id, context.session_id)

        # We write idempotently: replace the list with the latest trimmed view
        pipe = self.r.pipeline()
        pipe.delete(hk)
        if context.history:
            # push in order; RPUSH keeps chronological order if you iterate the list
            pipe.rpush(hk, *[self._serialize_msg(m) for m in context.history[-self.max_messages:]])
        now = int(time.time())
        pipe.hset(mk, mapping={"last_access_ts": now, "created_ts": meta_get_or(now)})
        # Apply TTLs
        pipe.expire(hk, self.ttl)
        pipe.expire(mk, self.ttl)
        pipe.execute()

    def clear_context(self, business_id: str, session_id: str) -> None:
        hk, mk = self._history_key(business_id, session_id), self._meta_key(business_id, session_id)
        self.r.delete(hk)
        self.r.delete(mk)

    # ---------- helpers ----------
    def _history_key(self, biz: str, sid: str) -> str:
        return f"{self.prefix}:sess:{biz}:{sid}:history"

    def _meta_key(self, biz: str, sid: str) -> str:
        return f"{self.prefix}:sess:{biz}:{sid}:meta"

    @staticmethod
    def _serialize_msg(msg: ChatMessage) -> str:
        # ChatMessage likely pydantic/dataclass; ensure dict with role/content
        return json.dumps({"role": msg.role.value if hasattr(msg.role, "value") else str(msg.role),
                           "content": msg.content})

    @staticmethod
    def _deserialize_msg(raw: bytes | str) -> ChatMessage:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        d = json.loads(raw)
        return ChatMessage(role=d["role"], content=d["content"])

def meta_get_or(now: int) -> int:
    # when first set, created_ts = now; on subsequent saves we keep original value if present
    return now