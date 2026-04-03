# context_engine/client/mcp/tool_executor.py
import asyncio
from typing import Any, Dict, List, Optional

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool

from context_engine.cache.mcp_tool_cache import MCPToolCache
from context_engine.client.mcp.interfaces.interfaces import ToolExecutor
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("mcp-client")

# Default timeout for tool execution (30 seconds)
DEFAULT_TOOL_TIMEOUT = 30.0


class ToolInvoker(ToolExecutor):
    """
    Parallel tool executor with per-tool caching and timeout.
    
    All selected tools run concurrently via asyncio.gather.
    Each tool is isolated — a timeout or failure in one doesn't affect others.
    Results are returned in the same order as tool_calls for deterministic behavior.
    """
    
    def __init__(self, tool_cache: Optional[MCPToolCache] = None, timeout: float = DEFAULT_TOOL_TIMEOUT):
        self.tool_cache = tool_cache
        self.timeout = timeout

    async def execute(self, tool_calls: List[Dict[str, Any]], tools: List[BaseTool], *,
            config: Dict[str, Any] | None = None, **kwargs: Any, ) -> List[ToolMessage]:
        """
        Execute tool calls in parallel.
        
        All selected tools run concurrently via asyncio.gather.
        Each tool has its own timeout — a slow tool doesn't block others.
        Results are returned in the same order as tool_calls.
        """
        tool_map = {tool.name: tool for tool in tools}
        business_id = kwargs.get("business_id")

        if not tool_calls:
            return []

        # Execute all tools concurrently
        tasks = [
            self._execute_single_tool(tc, tool_map, config, business_id)
            for tc in tool_calls
        ]
        results = await asyncio.gather(*tasks, return_exceptions=False)

        return list(results)

    async def _execute_single_tool(
        self,
        tool_call: Dict[str, Any],
        tool_map: Dict[str, BaseTool],
        config: Dict[str, Any] | None,
        business_id: Optional[str],
    ) -> ToolMessage:
        """
        Execute a single tool call with caching and timeout.
        
        Isolated per-tool: failures in one tool don't affect others.
        Returns a ToolMessage in all cases (success, timeout, error).
        """
        tool_name = tool_call["name"]
        tool_function = tool_map.get(tool_name)

        if not tool_function:
            logger.error(f"Tool not found: {tool_name}",
                extra={"business_id": business_id, "tool_name": tool_name})
            return ToolMessage(
                content=f"Tool '{tool_name}' is not available.",
                tool_call_id=tool_call["id"],
                name=tool_name,
            )

        arguments: Dict[str, Any] = dict(tool_call.get("args") or {})

        # Check cache
        if self.tool_cache:
            try:
                cached_result = await self.tool_cache.get_tool_result(
                    tool_name, arguments, business_id=business_id
                )
                if cached_result is not None:
                    logger.info(f"Using cached result for tool {tool_name}",
                        extra={"business_id": business_id})
                    content = cached_result if isinstance(cached_result, str) else str(cached_result)
                    return ToolMessage(content=content, tool_call_id=tool_call["id"], name=tool_name)
            except Exception as e:
                logger.warning(f"Tool cache read failed for {tool_name}: {e}",
                    extra={"business_id": business_id})

        # Execute with timeout
        invoke_kwargs: Dict[str, Any] = {}
        if config is not None:
            invoke_kwargs["config"] = config

        try:
            result = await asyncio.wait_for(
                tool_function.ainvoke(arguments, **invoke_kwargs),
                timeout=self.timeout,
            )
            content = result if isinstance(result, str) else str(result)

            # Cache successful result
            if self.tool_cache:
                try:
                    await self.tool_cache.set_tool_result(
                        tool_name, arguments, result, business_id=business_id
                    )
                except Exception as e:
                    logger.warning(f"Tool cache write failed for {tool_name}: {e}",
                        extra={"business_id": business_id})

            return ToolMessage(content=content, tool_call_id=tool_call["id"], name=tool_name)

        except asyncio.TimeoutError:
            logger.error(f"Tool execution timed out for {tool_name} after {self.timeout}s",
                extra={"business_id": business_id, "tool_name": tool_name})
            return ToolMessage(
                content=f"Tool '{tool_name}' timed out after {self.timeout}s",
                tool_call_id=tool_call["id"],
                name=tool_name,
            )
        except Exception as e:
            logger.error(f"Tool execution failed for {tool_name}: {e}",
                extra={"business_id": business_id, "tool_name": tool_name})
            return ToolMessage(
                content=f"Tool '{tool_name}' failed: {str(e)}",
                tool_call_id=tool_call["id"],
                name=tool_name,
            )