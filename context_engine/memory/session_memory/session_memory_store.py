# context_engine/memory/session_memory_store.py
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Optional, Dict, List, Any

from langchain_core.messages import ChatMessage

from context_engine.models.session import SessionContext

class SessionMemoryStore(ABC):
    """Abstract store for short-term chat memory, scoped by (business_id, session_id)."""

    @abstractmethod
    def load_context(self, business_id: str, session_id: str) -> Optional[SessionContext]:
        """Load last known session context, or None if not found/expired."""
        raise NotImplementedError

    @abstractmethod
    def save_context(self, context: SessionContext) -> None:
        """Persist (and trim) the session context; refresh TTL."""
        raise NotImplementedError

    @abstractmethod
    def update_meta(self, business_id: str, session_id: str, meta_patch: Dict[str, Any]) -> None:
        """Merge-only update to meta; do not touch history."""

    @abstractmethod
    def trim_history_keep_last(self, business_id: str, session_id: str, keep_last: int) -> None:
        """Keep only last N messages in history."""

    @abstractmethod
    def append_messages(self, business_id: str, session_id: str, msgs: List[ChatMessage]) -> None:
        """Efficient append with maxlen enforcement."""

    @abstractmethod
    def clear_context(self, business_id: str, session_id: str) -> None:
        """Delete a session’s memory explicitly (e.g., on user reset)."""
        raise NotImplementedError