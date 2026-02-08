# context_engine/models/session_context.py
from enum import Enum
from typing import List, Dict, Any, Optional

from pydantic import BaseModel, Field


class Role(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"


class ChatMessage(BaseModel):
    role: str
    content: str
    meta: Dict[str, Any] = Field(default_factory=dict)


class SessionContext(BaseModel):
    """
    Session context for chat conversations.
    
    Keyed by (business_id, user_id, session_id) to ensure:
    - business_id: Multi-tenant isolation
    - user_id: Privacy between users in same business
    - session_id: Multiple conversation threads per user
    """
    session_id: str
    business_id: str
    user_id: Optional[str] = Field(default=None, description="User ID for per-user chat isolation")
    history: List[ChatMessage] = Field(default_factory=list)
    meta: Dict[str, Any] = Field(default_factory=dict)



