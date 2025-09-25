# context_engine/client/mcp/interfaces.py
from __future__ import annotations
from typing import Protocol, List, Dict, Any, Optional, Mapping
from langchain_core.messages import BaseMessage
from langchain_core.tools import BaseTool
from langchain.memory.chat_memory import BaseChatMemory

class ToolLoader(Protocol):
    async def load(self) -> List[BaseTool]: ...

class ToolSelector(Protocol):
    async def select_tool(self, user_query: str, tools: List[BaseTool], **kwargs) -> Dict[str, Any]:
        """
        Returns an LLM message that includes tool calls (LC 'tool_calls' format)
        and can be appended to the prompt (e.g., an AIMessage with tool_calls).
        """

class ToolExecutor(Protocol):
    async def execute(self, calls: List[Dict[str, Any]], tools: List[BaseTool], **kwargs) -> List[BaseMessage]: ...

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

class LLMClient(Protocol):
    async def ainvoke(self, messages: List[BaseMessage], **kwargs) -> Any: ...

class MCPTransport(Protocol):
    async def __aenter__(self): ...
    async def __aexit__(self, exc_type, exc, tb): ...
    @property
    def sessions(self) -> Mapping[str, Any]: ...