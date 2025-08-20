# context_engine/client/mcp/tool_executor.py
import json
from typing import Dict, List, Any
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from context_engine.client.mcp.interfaces.interfaces import ToolExecutor

class DefaultToolExecutor(ToolExecutor):
    async def execute(self, calls: List[Dict[str, Any]], tools: List[BaseTool], **kwargs) -> List[ToolMessage]:
        tool_map = {t.name: t for t in tools}
        results: List[ToolMessage] = []
        for call in calls:
            tool_func = tool_map[call["name"]]
            args = call.get("args") or {}
            res = await tool_func.ainvoke(args, **kwargs)
            results.append(ToolMessage(content=res, tool_call_id=call["id"], name=call["name"]))
        return results