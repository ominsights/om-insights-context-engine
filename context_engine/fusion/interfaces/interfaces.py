# context_engine/client/mcp/interfaces.py
from __future__ import annotations
from typing import Protocol, List, Dict, Any, Optional, Mapping
from langchain_core.messages import BaseMessage
from langchain_core.tools import BaseTool


class MessageBuilder(Protocol):
    def build_system_prefix(self, mcp_context) -> List[BaseMessage]: ...
    def assemble_final(
        self,
        system_prefix: List[BaseMessage],
        chat_history: List[BaseMessage],
        current_user_turn: BaseMessage,
        tool_selection_msg: Optional[BaseMessage],
        tool_result_msgs: List[BaseMessage],
        summary_memory: str
    ) -> List[BaseMessage]: ...

class PostProcessor(Protocol):
    def process_tool_messages(self, messages: List[BaseMessage]) -> List[BaseMessage]: ...

class Tracer(Protocol):
    def start(self, name: str, **kwargs): ...
    def update(self, **kwargs): ...
    def flush(self): ...
