"""Internal base class for concrete session-memory stores.

Use :mod:`context_engine.memory.session_memory.protocols` for narrow external
DI contracts. Use this base only when implementing a real session-memory store.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Dict, List, Any

from langchain_core.messages import ChatMessage

from context_engine.models.session import SessionContext
from context_engine.memory.session_memory.protocols import SessionMemoryStoreProtocol

__all__ = ["BaseSessionMemoryStore"]


class BaseSessionMemoryStore(SessionMemoryStoreProtocol, ABC):
	"""
	Base class for concrete short-term session-memory stores.
	
	Scoped by (business_id, user_id, session_id) to ensure:
	- Multi-tenant isolation (business_id)
	- Per-user privacy within a business (user_id)
	- Multiple conversation threads per user (session_id)
	
	When user_id is None, falls back to business_id + session_id only
	(backward compatibility for anonymous/system contexts).
	"""
	
	@abstractmethod
	def load_context(self, business_id: str, session_id: str, user_id: Optional[str] = None) -> Optional[
		SessionContext]:
		"""Load last known session context, or None if not found/expired."""
		raise NotImplementedError
	
	@abstractmethod
	def save_context(self, context: SessionContext) -> None:
		"""Persist (and trim) the session context; refresh TTL."""
		raise NotImplementedError
	
	@abstractmethod
	def update_meta(self, business_id: str, session_id: str, meta_patch: Dict[str, Any],
					user_id: Optional[str] = None) -> None:
		"""Merge-only update to meta; do not touch history."""
	
	@abstractmethod
	def trim_history_keep_last(self, business_id: str, session_id: str, keep_last: int,
							   user_id: Optional[str] = None) -> None:
		"""Keep only last N messages in history."""
	
	@abstractmethod
	def append_messages(self, business_id: str, session_id: str, msgs: List[ChatMessage],
						user_id: Optional[str] = None) -> None:
		"""Efficient append with maxlen enforcement."""
	
	@abstractmethod
	def clear_context(self, business_id: str, session_id: str, user_id: Optional[str] = None) -> None:
		"""Delete a session's memory explicitly (e.g., on user reset)."""
		raise NotImplementedError
	
	@abstractmethod
	def list_user_sessions(self, business_id: str, user_id: str) -> List[str]:
		"""List all session IDs for a user within a business (for session sync across devices)."""
		raise NotImplementedError
