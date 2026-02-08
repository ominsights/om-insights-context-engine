# context_engine/memory/inmemory_session_memory_store.py
from __future__ import annotations
import time
import threading
from collections import deque
from typing import Dict, Tuple, Optional, Deque, Any, List

from context_engine.models.session import ChatMessage, SessionContext
from .session_memory_store import SessionMemoryStore


class InMemorySessionMemoryStore(SessionMemoryStore):
    """
    A thread-safe, in-memory store for session contexts with TTL and message limits.
    
    Keys are (business_id, user_id, session_id) tuples for proper isolation:
    - business_id: Multi-tenant isolation
    - user_id: Per-user privacy (can be None for backward compatibility)
    - session_id: Conversation thread identifier
    
    Features:
    - Thread-safe operations for use in concurrent environments.
    - Hard TTL: Automatically purges entire sessions after a configured lifetime.
    - Idle TTL: Clears chat history for idle sessions while preserving metadata.
    - History Truncation: Limits the number of messages stored per session.
    - Background Cleanup: Periodically cleans up expired and idle sessions.
    - Manual GC Control: Allows starting and stopping the cleanup thread manually.
    """

    def __init__(
        self,
        *,
        ttl_seconds: int = 60 * 60,
        max_messages: int = 50,
        idle_ttl_seconds: int = 15 * 60,
        sweep_interval_seconds: int = 60,
        start_background_gc: bool = True,
    ):
        self.ttl = ttl_seconds
        self.idle_ttl = idle_ttl_seconds
        self.sweep_interval = sweep_interval_seconds
        self.max_messages = max_messages
        # Key: (business_id, user_id, session_id) - user_id can be None
        self._buf: Dict[Tuple[str, Optional[str], str], Deque[ChatMessage]] = {}
        self._meta: Dict[Tuple[str, Optional[str], str], Dict[str, int]] = {}
        self._ctx_meta: Dict[Tuple[str, Optional[str], str], Dict[str, Any]] = {}
        # Index for listing user sessions: (business_id, user_id) -> set of session_ids
        self._user_sessions: Dict[Tuple[str, str], set] = {}

        # threading primitives
        self._lock = threading.Lock()
        self._gc_stop = threading.Event()
        self._gc_thread: Optional[threading.Thread] = None
        if start_background_gc:
            self.start_gc()

    # ----------------- public API -----------------

    def start_gc(self) -> None:
        if self._gc_thread and self._gc_thread.is_alive():
            return
        self._gc_stop.clear()
        self._gc_thread = threading.Thread(target=self._gc_loop, name="SessionStoreGC", daemon=True)
        self._gc_thread.start()

    def stop_gc(self) -> None:
        """Stop the background GC thread."""
        self._gc_stop.set()
        if self._gc_thread and self._gc_thread.is_alive():
            self._gc_thread.join(timeout=1.0)

    def _make_key(self, business_id: str, session_id: str, user_id: Optional[str] = None) -> Tuple[str, Optional[str], str]:
        """Create consistent key tuple.
        
        BACKWARD COMPATIBILITY: When user_id is None, the key structure
        remains compatible with sessions created before user_id was added.
        """
        return (business_id, user_id, session_id)

    # ----------------- Base methods -----------------

    def load_context(self, business_id: str, session_id: str, user_id: Optional[str] = None) -> Optional[SessionContext]:
        k = self._make_key(business_id, session_id, user_id)
        with self._lock:
            self._sweep_key(k)
            now = int(time.time())
            if k not in self._buf:
                if k in self._ctx_meta:
                    self._meta.setdefault(k, {"created_ts": now, "last_access_ts": now})
                    self._meta[k]["last_access_ts"] = now
                    return SessionContext(
                        business_id=business_id,
                        user_id=user_id,
                        session_id=session_id,
                        history=[],
                        meta=dict(self._ctx_meta.get(k, {}))
                    )
                return None

            self._meta[k]["last_access_ts"] = now
            return SessionContext(
                business_id=business_id,
                user_id=user_id,
                session_id=session_id,
                history=list(self._buf[k])[-self.max_messages:],
                meta=dict(self._ctx_meta.get(k, {})),
            )

    def save_context(self, context: SessionContext) -> None:
        k = self._make_key(context.business_id, context.session_id, context.user_id)
        with self._lock:
            self._sweep_key(k)
            dq = deque(context.history[-self.max_messages:], maxlen=self.max_messages)
            self._buf[k] = dq
            now = int(time.time())
            self._meta.setdefault(k, {"created_ts": now, "last_access_ts": now})
            self._meta[k]["last_access_ts"] = now
            self._ctx_meta[k] = dict(context.meta or {})
            if context.user_id:
                user_key = (context.business_id, context.user_id)
                if user_key not in self._user_sessions:
                    self._user_sessions[user_key] = set()
                self._user_sessions[user_key].add(context.session_id)

    def clear_context(self, business_id: str, session_id: str, user_id: Optional[str] = None) -> None:
        k = self._make_key(business_id, session_id, user_id)
        with self._lock:
            self._buf.pop(k, None)
            self._meta.pop(k, None)
            self._ctx_meta.pop(k, None)
            if user_id:
                user_key = (business_id, user_id)
                if user_key in self._user_sessions:
                    self._user_sessions[user_key].discard(session_id)

    def update_meta(self, business_id: str, session_id: str, meta_patch: Dict[str, Any], user_id: Optional[str] = None) -> None:
        k = self._make_key(business_id, session_id, user_id)
        with self._lock:
            self._sweep_key(k)
            now = int(time.time())
            self._meta.setdefault(k, {"created_ts": now, "last_access_ts": now})
            self._meta[k]["last_access_ts"] = now
            base = self._ctx_meta.get(k) or {}
            base.update(meta_patch or {})
            self._ctx_meta[k] = base

    def trim_history_keep_last(self, business_id: str, session_id: str, keep_last: int, user_id: Optional[str] = None) -> None:
        k = self._make_key(business_id, session_id, user_id)
        with self._lock:
            self._sweep_key(k)
            dq = self._buf.get(k)
            if dq is None:
                return
            items = list(dq)[-max(0, keep_last):]
            self._buf[k] = deque(items, maxlen=self.max_messages)
            self._meta[k]["last_access_ts"] = int(time.time())

    def append_messages(self, business_id: str, session_id: str, msgs: List[ChatMessage], user_id: Optional[str] = None) -> None:
        k = self._make_key(business_id, session_id, user_id)
        with self._lock:
            self._sweep_key(k)
            dq = self._buf.get(k) or deque(maxlen=self.max_messages)
            for m in msgs:
                dq.append(m)
            self._buf[k] = dq
            now = int(time.time())
            self._meta.setdefault(k, {"created_ts": now, "last_access_ts": now})
            self._meta[k]["last_access_ts"] = now
            if user_id:
                user_key = (business_id, user_id)
                if user_key not in self._user_sessions:
                    self._user_sessions[user_key] = set()
                self._user_sessions[user_key].add(session_id)

    def list_user_sessions(self, business_id: str, user_id: str) -> List[str]:
        """List all session IDs for a user within a business."""
        with self._lock:
            user_key = (business_id, user_id)
            return list(self._user_sessions.get(user_key, set()))

    # ----------------- internal GC -----------------

    def _gc_loop(self) -> None:
        while not self._gc_stop.is_set():
            try:
                now = int(time.time())
                with self._lock:
                    for k in list(self._meta.keys()):
                        self._sweep_key(k, now=now)
            finally:
                self._gc_stop.wait(self.sweep_interval)

    def _sweep_key(self, k: Tuple[str, Optional[str], str], *, now: Optional[int] = None) -> None:
        meta = self._meta.get(k)
        if not meta:
            return
        now = now or int(time.time())
        business_id, user_id, session_id = k
        # hard TTL
        if now - meta.get("last_access_ts", 0) > self.ttl:
            self._buf.pop(k, None)
            self._meta.pop(k, None)
            self._ctx_meta.pop(k, None)
            if user_id:
                user_key = (business_id, user_id)
                if user_key in self._user_sessions:
                    self._user_sessions[user_key].discard(session_id)
            return
        # idle TTL (soft) — clears just history, preserves meta
        if now - meta.get("last_access_ts", 0) > self.idle_ttl:
            self._buf.pop(k, None)
            meta["last_access_ts"] = now
