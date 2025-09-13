# context_engine/models/session_context.py

from typing import List, Optional
from pydantic import BaseModel
from enum import Enum

class Role(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
class ChatMessage(BaseModel):
    role: Role
    content: str
    meta: Optional[dict] = None
class SessionContext(BaseModel):
    session_id: str
    business_id: str
    history: List[ChatMessage] = []



