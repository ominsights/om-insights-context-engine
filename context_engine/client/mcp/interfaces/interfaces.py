# context_engine/client/mcp/interfaces.py
from __future__ import annotations
from typing import Protocol, List, Dict, Any, Optional, Mapping, TYPE_CHECKING
from langchain_core.messages import BaseMessage
from langchain_core.tools import BaseTool
from context_engine.models.business_context import BusinessContext


class ToolLoader(Protocol):
    def set_business_context(self, context: BusinessContext) -> None: ...
    async def load(self) -> List[BaseTool]: ...

class ToolSelector(Protocol):
    async def select_tool(self, user_query: str, tools: List[BaseTool], **kwargs) -> Dict[str, Any]:
        """
        Returns an LLM message that includes tool calls (LC 'tool_calls' format)
        and can be appended to the prompt (e.g., an AIMessage with tool_calls).
        """

class ToolExecutor(Protocol):
    async def execute(self, calls: List[Dict[str, Any]], tools: List[BaseTool], **kwargs) -> List[BaseMessage]: ...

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