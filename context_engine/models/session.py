# context_engine/models/session_context.py
from enum import Enum
from typing import List, Dict, Any

from pydantic import BaseModel, Field


class Role(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
class ChatMessage(BaseModel):
    role: str
    content: str
    meta: Dict[str, Any] = Field(default_factory=dict)

class SessionContext(BaseModel):
    session_id: str
    business_id: str
    history: List[ChatMessage] = Field(default_factory=list)
    meta: Dict[str, Any] = Field(default_factory=dict)



