# context_engine/client/mcp/tool_selector.py
from typing import Dict, Any, List

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI

from context_engine.client.mcp.interfaces.interfaces import ToolSelector, LLMClient

class LLMToolSelector(ToolSelector):
    def __init__(self, llm: BaseChatModel) -> None:
        self.llm = llm  # Must support .bind_tools([...]).ainvoke(...)

    async def select_tool(self, user_query: str, tools: List[BaseTool], **kwargs) -> Dict[str, Any]:
        llm_with_tools = self.llm.bind_tools(tools)  # type: ignore[attr-defined]
        tool_call_info: BaseMessage = await llm_with_tools.ainvoke(user_query, **kwargs)
        #TODO: Add log for first llm call for input and output tokens
        return {
            "selection_message": tool_call_info,
            "tool_calls": getattr(tool_call_info, "tool_calls", []) or []
        }