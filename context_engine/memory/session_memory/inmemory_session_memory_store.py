# context_engine/memory/inmemory_session_memory_store.py
from __future__ import annotations
import time, threading
from collections import deque
from typing import Dict, Tuple, Optional, Deque, Any, List
from context_engine.models.session import ChatMessage, SessionContext
from .session_memory_store import SessionMemoryStore


class InMemorySessionMemoryStore(SessionMemoryStore):
    """A thread-safe, in-memory store for session contexts with TTL and message limits."""
    # - Stores session data in process memory for fast access.
    # - Thread-safe operations for use in concurrent environments.
    # - Hard TTL: Automatically purges entire sessions after a configured lifetime.
    # - Idle TTL: Clears chat history for idle sessions while preserving metadata.
    # - History Truncation: Limits the number of messages stored per session.
    # - Background Cleanup: Periodically cleans up expired and idle sessions.
    # - Manual GC Control: Allows starting and stopping the cleanup thread manually.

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
        self._buf: Dict[Tuple[str, str], Deque[ChatMessage]] = {}
        # _meta keeps timestamps; _ctx_meta keeps user meta (rolling_summary, etc.)
        self._meta: Dict[Tuple[str, str], Dict[str, int]] = {}
        self._ctx_meta: Dict[Tuple[str, str], Dict[str, Any]] = {}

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
        """
        Stop the background GC thread.
        
        IMPORTANT: Call this in your app shutdown hook or test teardown
        to prevent resource leaks and ensure clean shutdown.
        """
        self._gc_stop.set()
        if self._gc_thread and self._gc_thread.is_alive():
            self._gc_thread.join(timeout=1.0)

    # ----------------- Base methods -----------------

    def load_context(self, business_id: str, session_id: str) -> Optional[SessionContext]:
        k = (business_id, session_id)
        with self._lock:
            self._sweep_key(k)
            now = int(time.time())
            # If no history but meta exists, return empty history + meta
            if k not in self._buf:
                if k in self._ctx_meta:
                    self._meta.setdefault(k, {"created_ts": now, "last_access_ts": now})
                    self._meta[k]["last_access_ts"] = now
                    return SessionContext(
                        business_id=business_id,
                        session_id=session_id,
                        history=[],  # empty history (soft reset)
                        meta=dict(self._ctx_meta.get(k, {}))  # preserved meta
                    )
                return None

            self._meta[k]["last_access_ts"] = now
            return SessionContext(
                business_id=business_id,
                session_id=session_id,
                history=list(self._buf[k])[-self.max_messages:],
                meta=dict(self._ctx_meta.get(k, {})),
            )

    def save_context(self, context: SessionContext) -> None:
        k = (context.business_id, context.session_id)
        with self._lock:
            self._sweep_key(k)  # sweep this key by TTL/idle
            dq = deque(context.history[-self.max_messages:], maxlen=self.max_messages)
            self._buf[k] = dq
            now = int(time.time())
            self._meta.setdefault(k, {"created_ts": now, "last_access_ts": now})
            self._meta[k]["last_access_ts"] = now
            self._ctx_meta[k] = dict(context.meta or {})

    def clear_context(self, business_id: str, session_id: str) -> None:
        k = (business_id, session_id)
        with self._lock:
            self._buf.pop(k, None)
            self._meta.pop(k, None)
            self._ctx_meta.pop(k, None)

    def update_meta(self, business_id: str, session_id: str, meta_patch: Dict[str, Any]) -> None:
        k = (business_id, session_id)
        with self._lock:
            self._sweep_key(k)
            now = int(time.time())
            self._meta.setdefault(k, {"created_ts": now, "last_access_ts": now})
            self._meta[k]["last_access_ts"] = now
            base = self._ctx_meta.get(k) or {}
            base.update(meta_patch or {})
            self._ctx_meta[k] = base

    def trim_history_keep_last(self, business_id: str, session_id: str, keep_last: int) -> None:
        k = (business_id, session_id)
        with self._lock:
            self._sweep_key(k)
            dq = self._buf.get(k)
            if dq is None:
                return
            # re-wrap with a smaller maxlen while preserving the last items
            items = list(dq)[-max(0, keep_last):]
            self._buf[k] = deque(items, maxlen=self.max_messages)
            self._meta[k]["last_access_ts"] = int(time.time())

    def append_messages(self, business_id: str, session_id: str, msgs: List[ChatMessage]) -> None:
        k = (business_id, session_id)
        with self._lock:
            self._sweep_key(k)
            dq = self._buf.get(k) or deque(maxlen=self.max_messages)
            for m in msgs:
                dq.append(m)
            self._buf[k] = dq
            now = int(time.time())
            self._meta.setdefault(k, {"created_ts": now, "last_access_ts": now})
            self._meta[k]["last_access_ts"] = now
            # meta unchanged here
    # ----------------- internal GC -----------------

    def _gc_loop(self) -> None:
        # Sweep all keys periodically, removing those idle beyond idle_ttl,
        # and also TTL-expired keys via _sweep_key().
        while not self._gc_stop.is_set():
            try:
                now = int(time.time())
                with self._lock:
                    for k in list(self._meta.keys()):
                        self._sweep_key(k, now=now)
                # sleep outside lock
            finally:
                self._gc_stop.wait(self.sweep_interval)

    def _sweep_key(self, k: Tuple[str, str], *, now: Optional[int] = None) -> None:
        meta = self._meta.get(k)
        if not meta:
            return
        now = now or int(time.time())
        # hard TTL (existing behavior)
        if now - meta.get("last_access_ts", 0) > self.ttl:
            self._buf.pop(k, None)
            self._meta.pop(k, None)
            self._ctx_meta.pop(k, None)
            return
        # NEW: idle TTL (soft) — clears just history, preserves meta
        if now - meta.get("last_access_ts", 0) > self.idle_ttl:
            self._buf.pop(k, None)
            # keep _meta and _ctx_meta; refresh last access so it won't thrash
            meta["last_access_ts"] = now