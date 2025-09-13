# context_engine/models/session_context.py
from dataclasses import field
from typing import List, Optional, Dict, Any
from pydantic import BaseModel
from enum import Enum

class Role(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
class ChatMessage(BaseModel):
    role: Role
    content: str
    meta: Dict[str, Any] = field(default_factory=dict)
class SessionContext(BaseModel):
    session_id: str
    business_id: str
    history: List[ChatMessage] = []
    meta: Dict[str, Any] = field(default_factory=dict)



