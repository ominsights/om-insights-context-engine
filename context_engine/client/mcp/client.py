import asyncio
from typing import Optional
from context_engine.client.mcp.interfaces.interfaces import (
    ToolLoader, ToolSelector, ToolExecutor, PostProcessor, Tracer, MCPTransport, LLMClient
)
from .models import ToolStageResult
from shared_layer.logging import log_operation

class MCPClient:
    """
    MCP (Model Context Protocol) client for tool discovery, selection, and execution.
    
    This client handles the complete MCP tool lifecycle:
    - Loading available tools from MCP servers via transport
    - Selecting appropriate tools based on user query using LLM
    - Executing selected tools and collecting results
    - Post-processing tool results for downstream consumption
    
    The client operates independently of memory management and final LLM synthesis,
    focusing solely on MCP protocol operations.
    """

    def __init__(
        self,
        *,
        transport: MCPTransport,
        language_model_client: LLMClient,
        tool_loader: ToolLoader,
        tool_selector: ToolSelector,
        tool_executor: ToolExecutor,
        postprocessors: Optional[list[PostProcessor]] = None,
        tracer: Optional[Tracer] = None,
        timeout: int = 60,
    ) -> None:
        """
        Initialize the MCP Client with required components.
        
        Args:
            transport: MCP transport layer for server communication
            language_model_client: LLM client for tool selection decisions
            tool_loader: Component for loading available tools from MCP servers
            tool_selector: Strategy for selecting appropriate tools based on query
            tool_executor: Component for executing selected tools
            postprocessors: Optional list of processors to transform tool results
            tracer: Optional tracer for observability and debugging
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

    def run_tools(self, mcp_context) -> ToolStageResult:
        """
        Synchronous entry point for running the complete MCP tool stage.
        
        This method orchestrates the full tool lifecycle: loading available tools,
        selecting appropriate tools based on the query, executing selected tools,
        and post-processing results. It wraps the async implementation for
        synchronous callers.
        
        Note: This creates a new event loop with asyncio.run(), which blocks.
        For async contexts, use run_tools_async() instead for better performance.
        
        Args:
            mcp_context: Context object containing request, session info, and resources
            
        Returns:
            ToolStageResult containing:
                - selection_message: LLM's tool selection reasoning
                - tool_calls: List of tools that were called
                - tool_result_messages: Results from tool execution
                - debug_logs: Optional debug information if errors occurred
        """
        return asyncio.run(self._run_tools_async(mcp_context))

    @log_operation(component="MCPClient")
    async def run_tools_async(self, mcp_context) -> ToolStageResult:
        """
        Asynchronous entry point for running the complete MCP tool stage.
        
        This is the preferred method for async contexts (like FastAPI handlers)
        as it doesn't block the event loop. It delegates to the internal
        _run_tools_async implementation.
        
        Args:
            mcp_context: Context object containing request, session info, and resources
            
        Returns:
            ToolStageResult containing:
                - selection_message: LLM's tool selection reasoning
                - tool_calls: List of tools that were called
                - tool_result_messages: Results from tool execution
                - debug_logs: Optional debug information if errors occurred
        """
        return await self._run_tools_async(mcp_context)

    async def _run_tools_async(self, mcp_context) -> ToolStageResult:
        """
        Asynchronous implementation of the MCP tool stage.
        
        Executes the complete tool lifecycle:
        1. Loads available tools from MCP servers via transport
        2. Uses LLM to select appropriate tools based on query
        3. Executes selected tools and collects results
        4. Post-processes tool results through configured processors
        
        If any errors occur, returns an empty result with debug logs rather
        than propagating exceptions, allowing the service layer to handle fallback.
        
        Args:
            mcp_context: Context object containing request, session info, and resources
            
        Returns:
            ToolStageResult with selection message, tool calls, and results.
            On error, returns empty result with error in debug_logs.
        """
        trace_span = None
        # Initialize tracing if available to enable observability across the tool stage
        # This helps diagnose issues in production without adding logging noise
        if self.tracer:
            request = mcp_context.request
            trace_span = self.tracer.start(
                name="mcp_tool_stage",
                user_id=request.user_id, session_id=request.session_id,
                tags=["mcp","tools"],
                input={"query": mcp_context.request.query}
            )
        try:
            # Use context manager to ensure transport cleanup even if errors occur
            # This prevents connection leaks to MCP servers
            async with self.transport:
                # Load all available tools from MCP servers
                # This is done dynamically to support hot-reloading of tool definitions
                tools = await self.tool_loader.load()

                # Extract conversation context from mcp_context for context-aware tool selection
                # This enables the LLM to understand follow-up questions and maintain continuity
                conversation_history = getattr(mcp_context, "history", None) or []
                conversation_summary = getattr(mcp_context, "summary_memory", None) or ""

                # Use LLM to intelligently select which tools to call based on the query
                # Now enhanced with conversation context for better accuracy on follow-up questions
                selection = await self.tool_selector.select_tool(
                    mcp_context.request.query, 
                    tools,
                    conversation_history=conversation_history,  # NEW: Pass conversation history
                    conversation_summary=conversation_summary,  # NEW: Pass conversation summary
                    config=getattr(mcp_context, "langchain_config", None),
                    business_id=mcp_context.request.business_id,
                    session_id=mcp_context.session_id,
                    conversation_id=mcp_context.conversation_id,
                )
                selection_message = selection.get("selection_message")
                tool_calls = selection.get("tool_calls", [])

                # Execute the selected tools and collect their results
                # Tools are executed in the order selected to maintain logical dependencies
                tool_result_messages = await self.tool_executor.execute(tool_calls, tools,
                    config=getattr(mcp_context, "langchain_config", None),
                    business_id=mcp_context.request.business_id,
                    session_id=mcp_context.session_id,
                    conversation_id=mcp_context.conversation_id,
                )

                # Apply post-processors to transform tool results for downstream consumption
                # This allows for formatting, filtering, or enrichment without modifying tool implementations
                for postprocessor in self.postprocessors:
                    tool_result_messages = postprocessor.process_tool_messages(tool_result_messages)

                if trace_span: self.tracer.update(output={"tool_calls": tool_calls})
                return ToolStageResult(
                    selection_message=selection_message,
                    tool_calls=tool_calls,
                    tool_result_messages=tool_result_messages,
                )
        except Exception as error:
            if trace_span: self.tracer.update(output={"error": str(error)})
            # Return empty result instead of raising to allow graceful degradation
            # The service layer can decide whether to proceed without tools or fail the request
            return ToolStageResult(selection_message=None, tool_calls=[], tool_result_messages=[], debug_logs=[str(error)])
        finally:
            # Ensure trace is flushed even if errors occurred to maintain observability
            if self.tracer: self.tracer.flush()