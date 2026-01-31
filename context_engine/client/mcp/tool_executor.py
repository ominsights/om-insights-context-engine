# context_engine/client/mcp/tool_executor.py
from typing import Any, Dict, List, Optional
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from context_engine.client.mcp.interfaces.interfaces import ToolExecutor
from context_engine.cache.mcp_tool_cache import MCPToolCache
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("mcp-client")


class ToolInvoker(ToolExecutor):
    """Invokes tools selected by LLM and returns results as ToolMessages."""
    
    def __init__(self, tool_cache: Optional[MCPToolCache] = None):
        self.tool_cache = tool_cache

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
                logger.error(f"Tool not found: {tool_name}")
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

            # Execute tool with raw arguments
            invoke_kwargs: Dict[str, Any] = {}
            if config is not None:
                invoke_kwargs["config"] = config

            try:
                result = await tool_function.ainvoke(arguments, **invoke_kwargs)
                content = result if isinstance(result, str) else str(result)
                results.append(ToolMessage(content=content, tool_call_id=tool_call["id"], name=tool_name))

                # Cache successful result
                if self.tool_cache:
                    try:
                        await self.tool_cache.set_tool_result(tool_name, arguments, result, business_id=business_id)
                    except Exception as e:
                        logger.warning(f"Tool cache write failed for {tool_name}: {e}",
                            extra={"business_id": business_id})

            except Exception as e:
                logger.error(f"Tool execution failed for {tool_name}: {e}")
                raise

        return results