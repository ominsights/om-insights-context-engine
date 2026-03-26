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
    """Invokes tools selected by LLM and returns results as ToolMessages."""
    
    def __init__(self, tool_cache: Optional[MCPToolCache] = None, timeout: float = DEFAULT_TOOL_TIMEOUT):
        self.tool_cache = tool_cache
        self.timeout = timeout

    async def execute(self, tool_calls: List[Dict[str, Any]], tools: List[BaseTool], *,
            config: Dict[str, Any] | None = None, **kwargs: Any, ) -> List[ToolMessage]:
        """
        Execute tool calls selected by LLM.
        
        Arguments are passed directly to tools without modification.
        Business context (business_id, session_id, etc.) is handled by the tool wrappers.
        """
        tool_map = {tool.name: tool for tool in tools}
        results: List[ToolMessage] = []

        business_id = kwargs.get("business_id")

        for tool_call in tool_calls:
            tool_name = tool_call["name"]
            tool_function = tool_map.get(tool_name)
            
            if not tool_function:
                logger.error(f"Tool not found: {tool_name}",
                    extra={"business_id": business_id, "tool_name": tool_name})
                results.append(ToolMessage(
                    content=f"Tool '{tool_name}' is not available.",
                    tool_call_id=tool_call["id"],
                    name=tool_name
                ))
                continue
                
            arguments: Dict[str, Any] = dict(tool_call.get("args") or {})

            # Check cache if enabled
            if self.tool_cache:
                try:
                    cached_result = await self.tool_cache.get_tool_result(tool_name, arguments, business_id=business_id)
                    if cached_result is not None:
                        logger.info(f"Using cached result for tool {tool_name}", extra={"business_id": business_id})
                        content = cached_result if isinstance(cached_result, str) else str(cached_result)
                        results.append(ToolMessage(content=content, tool_call_id=tool_call["id"], name=tool_name))
                        continue
                except Exception as e:
                    logger.warning(f"Tool cache read failed for {tool_name}: {e}",
                        extra={"business_id": business_id})

            # Execute tool with timeout
            invoke_kwargs: Dict[str, Any] = {}
            if config is not None:
                invoke_kwargs["config"] = config

            try:
                result = await asyncio.wait_for(
                    tool_function.ainvoke(arguments, **invoke_kwargs),
                    timeout=self.timeout
                )
                content = result if isinstance(result, str) else str(result)
                results.append(ToolMessage(content=content, tool_call_id=tool_call["id"], name=tool_name))

                # Cache successful result
                if self.tool_cache:
                    try:
                        await self.tool_cache.set_tool_result(tool_name, arguments, result, business_id=business_id)
                    except Exception as e:
                        logger.warning(f"Tool cache write failed for {tool_name}: {e}",
                            extra={"business_id": business_id})

            except asyncio.TimeoutError:
                logger.error(f"Tool execution timed out for {tool_name} after {self.timeout}s",
                    extra={"business_id": business_id, "tool_name": tool_name})
                # Return error message instead of crashing
                results.append(ToolMessage(
                    content=f"Tool '{tool_name}' timed out after {self.timeout}s",
                    tool_call_id=tool_call["id"],
                    name=tool_name
                ))
            except Exception as e:
                logger.error(f"Tool execution failed for {tool_name}: {e}",
                    extra={"business_id": business_id, "tool_name": tool_name})
                # Return error as ToolMessage so LLM can respond gracefully
                # instead of crashing the entire pipeline
                results.append(ToolMessage(
                    content=f"Tool '{tool_name}' failed: {str(e)}",
                    tool_call_id=tool_call["id"],
                    name=tool_name
                ))

        return results