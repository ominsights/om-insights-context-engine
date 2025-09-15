# context_engine/client/mcp/tool_executor.py
from typing import Any, Dict, List
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from context_engine.client.mcp.interfaces.interfaces import ToolExecutor

class DefaultToolExecutor(ToolExecutor):
    async def execute(
        self,
        calls: List[Dict[str, Any]],
        tools: List[BaseTool],
        *,
        config: Dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> List[ToolMessage]:
        """
        kwargs may include request_id, business_id, session_id, conversation_id.
        We enforce business_id (and optionally others) into tool args before execution.
        """
        tool_map = {t.name: t for t in tools}
        results: List[ToolMessage] = []

        # IDs passed from MCPClient._run_tools_async(...)
        business_id = kwargs.pop("business_id", None)
        session_id = kwargs.pop("session_id", None)
        conversation_id = kwargs.pop("conversation_id", None)
        request_id = kwargs.pop("request_id", None)

        for call in calls:
            tool_name = call["name"]
            tool_func = tool_map[tool_name]
            args: Dict[str, Any] = dict(call.get("args") or {})

            # ---- Enforce IDs into args (filters) ----
            filters = dict(args.get("filters") or {})
            if business_id:
                filters["business_id"] = business_id
            # optionally stamp these if your tool schemas expect them
            if session_id:
                filters.setdefault("session_id", session_id)
            if conversation_id:
                filters.setdefault("conversation_id", conversation_id)
            if request_id:
                filters.setdefault("request_id", request_id)
            if filters:
                args["filters"] = filters

            # ---- Forward remaining kwargs only as config (not raw kwargs) ----
            invoke_kwargs: Dict[str, Any] = {}
            if config is not None:
                invoke_kwargs["config"] = config

            res = await tool_func.ainvoke(args, **invoke_kwargs)

            # ToolMessage.content must be a string; coerce if needed
            content = res if isinstance(res, str) else str(res)
            results.append(ToolMessage(content=content, tool_call_id=call["id"], name=tool_name))

        return results