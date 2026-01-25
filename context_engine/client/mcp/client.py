"""
MCP Client for Context Engine.

Simplified client that leverages server-side tool filtering.
The MCP server handles all tool enablement logic via get_available_tools.

Key principles:
1. Don't duplicate tool logic - server handles everything
2. Cache get_available_tools response - reduces latency
3. Only send enabled tools to LLM - reduces tokens (900 → ~7)
4. Reuse MCP connections - don't create per request
"""

import asyncio
from typing import Optional, List, Any, Dict
from context_engine.client.mcp.interfaces.interfaces import (ToolLoader, ToolSelector, ToolExecutor, PostProcessor,
                                                             Tracer, MCPTransport, LLMClient)
from .models import ToolStageResult
from shared_layer.logging import log_operation, StructuredLogger

logger = StructuredLogger.get_logger("mcp-client")


class MCPClient:
    """
    MCP (Model Context Protocol) client for tool discovery, selection, and execution.
    
    This client follows a simple flow:
    1. Load tools from MCP server (server filters by business via get_available_tools)
    2. LLM selects which tools to call based on user query
    3. Execute selected tools
    4. Return results
    
    The MCP server handles all tool filtering logic. Client just passes business_id.
    """

    def __init__(self, *, transport: MCPTransport, language_model_client: LLMClient, tool_loader: ToolLoader,
            tool_selector: ToolSelector, tool_executor: ToolExecutor,
            postprocessors: Optional[list[PostProcessor]] = None, tracer: Optional[Tracer] = None,
            timeout: int = 60, ) -> None:
        """
        Initialize the MCP Client.
        
        Args:
            transport: MCP transport layer for server communication
            language_model_client: LLM client for tool selection
            tool_loader: Component for loading tools from MCP server
            tool_selector: LLM-based tool selector
            tool_executor: Component for executing selected tools
            postprocessors: Optional processors to transform tool results
            tracer: Optional tracer for observability
            timeout: Timeout in seconds for MCP operations (default: 60)
        """
        self.transport = transport
        self.language_model_client = language_model_client
        self.tool_loader = tool_loader
        self.tool_selector = tool_selector
        self.tool_executor = tool_executor
        self.postprocessors = postprocessors or []
        self.tracer = tracer
        self.timeout = timeout

        # Cache for available tools per business (TTL managed externally)
        # Key: business_id, Value: list of tools
        self._tools_cache: Dict[str, List[Any]] = {}

    def run_tools(self, mcp_context) -> ToolStageResult:
        """
        Synchronous entry point for MCP tool stage.
        
        Note: Creates new event loop. Use run_tools_async() in async contexts.
        """
        return asyncio.run(self._run_tools_async(mcp_context))

    @log_operation(component="MCPClient")
    async def run_tools_async(self, mcp_context) -> ToolStageResult:
        """
        Asynchronous entry point for MCP tool stage.
        
        Preferred method for FastAPI handlers.
        """
        return await self._run_tools_async(mcp_context)

    async def _run_tools_async(self, mcp_context) -> ToolStageResult:
        """
        Execute the MCP tool stage.
        
        Flow:
        1. Load available tools (server filters by business_id)
        2. LLM selects tools based on query + conversation context
        3. Execute selected tools
        4. Post-process and return results
        """
        trace_span = None
        business_id = mcp_context.request.business_id
        query = mcp_context.request.query

        if self.tracer:
            request = mcp_context.request
            trace_span = self.tracer.start(name="mcp_tool_stage", user_id=request.user_id,
                session_id=request.session_id, tags=["mcp", "tools"],
                input={"query": query, "business_id": business_id})

        try:
            async with self.transport:
                # ─────────────────────────────────────────────────────────────
                # STEP 1: Load available tools for this business
                # Server handles filtering via get_available_tools (~7 tools)
                # ─────────────────────────────────────────────────────────────
                tools = await self._get_tools_for_business(business_id)

                logger.info("Tools loaded for business", extra={"business_id": business_id, "tool_count": len(tools),
                    "tool_names": [getattr(t, 'name', 'unknown') for t in tools]})

                # ─────────────────────────────────────────────────────────────
                # STEP 2: LLM selects tools based on query
                # With only ~7 tools, LLM selection is fast and accurate
                # ─────────────────────────────────────────────────────────────
                conversation_history = getattr(mcp_context, "history", None) or []
                conversation_summary = getattr(mcp_context, "summary_memory", None) or ""

                selection = await self.tool_selector.select_tool(query, tools,
                    conversation_history=conversation_history, conversation_summary=conversation_summary,
                    config=getattr(mcp_context, "langchain_config", None), business_id=business_id,
                    session_id=mcp_context.session_id, conversation_id=mcp_context.conversation_id, )

                selection_message = selection.get("selection_message")
                tool_calls = selection.get("tool_calls", [])

                logger.info("Tools selected by LLM",
                    extra={"business_id": business_id, "selected_count": len(tool_calls),
                        "selected_tools": [tc.get("name") for tc in tool_calls] if tool_calls else []})

                # ─────────────────────────────────────────────────────────────
                # STEP 3: Execute selected tools
                # ─────────────────────────────────────────────────────────────
                tool_result_messages = await self.tool_executor.execute(tool_calls, tools,
                    config=getattr(mcp_context, "langchain_config", None), business_id=business_id,
                    session_id=mcp_context.session_id, conversation_id=mcp_context.conversation_id, )

                # ─────────────────────────────────────────────────────────────
                # STEP 4: Post-process results
                # ─────────────────────────────────────────────────────────────
                for postprocessor in self.postprocessors:
                    tool_result_messages = postprocessor.process_tool_messages(tool_result_messages)

                if trace_span:
                    self.tracer.update(output={"tool_calls": tool_calls, "tool_count": len(tools)})

                return ToolStageResult(selection_message=selection_message, tool_calls=tool_calls,
                    tool_result_messages=tool_result_messages, )

        except Exception as error:
            logger.error(f"MCP tool stage failed: {error}", extra={"business_id": business_id})
            if trace_span:
                self.tracer.update(output={"error": str(error)})
            return ToolStageResult(selection_message=None, tool_calls=[], tool_result_messages=[],
                debug_logs=[str(error)])
        finally:
            if self.tracer:
                self.tracer.flush()

    async def _get_tools_for_business(self, business_id: str) -> List[Any]:
        """
        Get available tools for a business.
        
        Uses cache if available, otherwise loads from MCP server.
        The MCP server's get_available_tools handles all filtering logic.
        
        Args:
            business_id: Business identifier
            
        Returns:
            List of enabled tools for this business
        """
        # Check cache first
        if business_id in self._tools_cache:
            logger.debug(f"Tools cache hit for {business_id}")
            return self._tools_cache[business_id]

        # Load from MCP server
        # The tool_loader calls get_available_tools which filters by business
        tools = await self.tool_loader.load()

        # Cache for future requests
        self._tools_cache[business_id] = tools

        return tools

    def clear_tools_cache(self, business_id: Optional[str] = None) -> None:
        """
        Clear the tools cache.
        
        Args:
            business_id: If provided, clear only this business. Otherwise clear all.
        """
        if business_id:
            self._tools_cache.pop(business_id, None)
        else:
            self._tools_cache.clear()
        logger.info(f"Tools cache cleared", extra={"business_id": business_id or "all"})
