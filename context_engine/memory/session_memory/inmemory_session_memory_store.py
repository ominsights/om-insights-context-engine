# context_engine/memory/inmemory_session_memory_store.py
from __future__ import annotations
import time
from collections import deque
from typing import Dict, Tuple, Optional, Deque, List

from context_engine.models.session import SessionContext, ChatMessage
from .session_memory_store import SessionMemoryStore
from langchain.memory.chat_memory import BaseChatMemory
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage, BaseMessage

from context_engine.models.session import SessionContext, ChatMessage as CEChatMessage

class InMemorySessionMemoryStore(SessionMemoryStore):
    """Process-local store with lazy TTL cleanup (good for dev/tests)."""

    def __init__(self, *, ttl_seconds: int = 60 * 60, max_messages: int = 50):
        self.ttl = ttl_seconds
        self.max_messages = max_messages
        self._buf: Dict[Tuple[str, str], Deque[ChatMessage]] = {}
        self._meta: Dict[Tuple[str, str], Dict[str, int]] = {}

    def load_context(self, business_id: str, session_id: str) -> Optional[SessionContext]:
        k = (business_id, session_id)
        self._sweep_expired(k)

        if k not in self._buf:
            return None

        self._meta[k]["last_access_ts"] = int(time.time())
        return SessionContext(
            business_id=business_id,
            session_id=session_id,
            history=list(self._buf[k])[-self.max_messages:],
        )

    def save_context(self, context: SessionContext) -> None:
        k = (context.business_id, context.session_id)
        self._sweep_expired(k)
        dq = deque(context.history[-self.max_messages:], maxlen=self.max_messages)
        self._buf[k] = dq
        now = int(time.time())
        self._meta.setdefault(k, {"created_ts": now, "last_access_ts": now})
        self._meta[k]["last_access_ts"] = now

    def clear_context(self, business_id: str, session_id: str) -> None:
        k = (business_id, session_id)
        self._buf.pop(k, None)
        self._meta.pop(k, None)

    # lazy TTL cleanup per key
    def _sweep_expired(self, k: Tuple[str, str]) -> None:
        meta = self._meta.get(k)
        if not meta:
            return
        if int(time.time()) - meta.get("last_access_ts", 0) > self.ttl:
            self._buf.pop(k, None)
            self._meta.pop(k, None)