# context_engine/client/mcp/tool_executor.py
from typing import Any, Dict, List, Optional
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from context_engine.client.mcp.interfaces.interfaces import ToolExecutor
from context_engine.cache.mcp_tool_cache import MCPToolCache
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("mcp-client")

class DefaultToolExecutor(ToolExecutor):
    def __init__(self, tool_cache: Optional[MCPToolCache] = None):
        """
        Initialize tool executor with optional caching.
        
        Args:
            tool_cache: Optional MCPToolCache instance for caching tool results
        """
        self.tool_cache = tool_cache
    
    async def execute(
        self,
        tool_calls: List[Dict[str, Any]],
        tools: List[BaseTool],
        *,
        config: Dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> List[ToolMessage]:
        """
        kwargs may include request_id, business_id, session_id, conversation_id.
        We enforce business_id (and optionally others) into tool args before execution.
        """
        tool_map = {tool.name: tool for tool in tools}
        results: List[ToolMessage] = []

        # IDs passed from MCPClient._run_tools_async(...)
        business_id = kwargs.pop("business_id", None)
        session_id = kwargs.pop("session_id", None)
        conversation_id = kwargs.pop("conversation_id", None)
        request_id = kwargs.pop("request_id", None)

        for tool_call in tool_calls:
            tool_name = tool_call["name"]
            tool_function = tool_map[tool_name]
            arguments: Dict[str, Any] = dict(tool_call.get("args") or {})

            # ---- Enforce IDs into args (filters) ----
            filters = dict(arguments.get("filters") or {})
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
                arguments["filters"] = filters

            # ---- Check cache if enabled ----
            cached_result = None
            if self.tool_cache:
                try:
                    cached_result = await self.tool_cache.get_tool_result(tool_name, arguments)
                    if cached_result is not None:
                        logger.info(f"Using cached result for tool {tool_name}")
                        content = cached_result if isinstance(cached_result, str) else str(cached_result)
                        results.append(ToolMessage(content=content, tool_call_id=tool_call["id"], name=tool_name))
                        continue
                except Exception as e:
                    logger.warning(
                        f"Tool cache read failed for {tool_name}, executing tool normally: {e}",
                        extra={"degraded_mode": True, "component": "tool_cache"}
                    )
                    # Continue with normal execution on cache error

            # ---- Forward remaining kwargs only as config (not raw kwargs) ----
            invoke_kwargs: Dict[str, Any] = {}
            if config is not None:
                invoke_kwargs["config"] = config

            # Execute tool
            try:
                result = await tool_function.ainvoke(arguments, **invoke_kwargs)

                # ToolMessage.content must be a string; coerce if needed
                content = result if isinstance(result, str) else str(result)
                results.append(ToolMessage(content=content, tool_call_id=tool_call["id"], name=tool_name))
                
                # ---- Cache successful result ----
                if self.tool_cache:
                    try:
                        await self.tool_cache.set_tool_result(tool_name, arguments, result)
                    except Exception as e:
                        logger.warning(
                            f"Tool cache write failed for {tool_name}, continuing without caching: {e}",
                            extra={"degraded_mode": True, "component": "tool_cache"}
                        )
                        # Don't fail the request if caching fails
            
            except Exception as e:
                # Tool execution failed - don't cache error results
                logger.error(f"Tool execution failed for {tool_name}: {e}")
                # Re-raise to let caller handle the error
                raise

        return results