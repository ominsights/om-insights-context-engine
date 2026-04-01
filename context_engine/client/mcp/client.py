"""
MCP Client for Context Engine.

Orchestrates tool discovery, selection, and execution via MCP server.

Architecture:
- Tool Gateway: MCP server exposes get_available_tools and execute_tool
- Business Context: Domain and tier determine which tools are available
- LLM Selection: LLM chooses from filtered tools based on user query

Flow:
1. Load tools via get_available_tools (filtered by domain/tier)
2. LLM selects tools based on query
3. Execute via execute_tool gateway
4. Return results for prompt building
"""

import asyncio
import json
from typing import Optional, List, Any

from context_engine.client.mcp.interfaces.interfaces import (ToolLoader, ToolSelector, ToolExecutor, PostProcessor,
                                                             Tracer, MCPTransport, LLMClient)
from context_engine.core.interfaces import ToolExecutorProtocol
from context_engine.models.business_context import BusinessContext
from shared_layer.logging import log_operation, StructuredLogger
from .models import ToolStageResult

logger = StructuredLogger.get_logger("mcp-client")


class MCPClient(ToolExecutorProtocol):
    """
    MCP client for tool discovery, selection, and execution.
    
    Flow:
    1. Load tools via get_available_tools (server filters by domain/tier)
    2. LLM selects which tools to call based on user query
    3. Execute selected tools via execute_tool gateway
    4. Return results for prompt building
    """

    def __init__(self, *, transport: MCPTransport, language_model_client: LLMClient, tool_loader: ToolLoader,
            tool_selector: ToolSelector, tool_executor: ToolExecutor,
            postprocessors: Optional[list[PostProcessor]] = None, tracer: Optional[Tracer] = None,
            timeout: int = 60, ) -> None:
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
        1. Set business context on tool loader
        2. Load available tools (server filters by domain/tier)
        3. LLM selects tools based on query
        4. Execute selected tools
        5. Post-process and return results
        """
        trace_span = None
        request = mcp_context.request
        business_id = request.business_id
        query = request.query

        # Extract business context from request
        domain = getattr(request, 'domain', 'all')
        tier = getattr(request, 'tier', 'free')

        if self.tracer:
            trace_span = self.tracer.start(name="mcp_tool_stage", user_id=request.user_id,
                session_id=request.session_id, tags=["mcp", "tools"],
                input={"query": query, "business_id": business_id, "domain": domain, "tier": tier})

        # Extract request-level filters (e.g. document_id for scoped search)
        # These will be injected into tool_call args to flow through to MCP handlers
        request_filters = getattr(request, 'filters', None) or {}

        try:
            async with self.transport:
                # ─────────────────────────────────────────────────────────────
                # STEP 1: Set business context and load filtered tools
                # Server returns only tools available for this domain/tier
                # ─────────────────────────────────────────────────────────────
                business_context = BusinessContext(business_id=business_id, domain=domain, tier=tier)
                self.tool_loader.set_business_context(business_context)

                tools = await self.tool_loader.load()

                logger.info("Tools loaded for business",
                    extra={"business_id": business_id, "domain": domain, "tier": tier, "tool_count": len(tools),
                        "tool_names": [getattr(t, 'name', 'unknown') for t in tools]})

                # ─────────────────────────────────────────────────────────────
                # STEP 2: Tool Selection
                # If active_tools provided by frontend, skip LLM selection
                # Otherwise, LLM selects tools based on query
                # ─────────────────────────────────────────────────────────────
                active_tools = getattr(request, 'active_tools', None)
                
                if active_tools:
                    # Frontend specified tools - skip LLM selection (~500ms saved)
                    # Validate that requested tools exist in available tools
                    available_tool_names = {getattr(t, 'name', '') for t in tools}
                    valid_tools = [t for t in active_tools if t in available_tool_names]
                    invalid_tools = [t for t in active_tools if t not in available_tool_names]
                    
                    if invalid_tools:
                        logger.warning("Some active_tools not found in available tools",
                            extra={"business_id": business_id, "invalid_tools": invalid_tools})
                    
                    # Generate unique IDs for tool calls (required by ToolMessage)
                    import uuid
                    
                    # Inject query into tool args so tools like document_search have context
                    base_args = {"query": query} if query else {}
                    tool_calls = [{"name": tool_name, "args": base_args.copy(), "id": str(uuid.uuid4())} for tool_name in valid_tools]
                    selection_message = None
                    
                    logger.info("Using frontend-specified active_tools, skipping LLM selection",
                        extra={"business_id": business_id, "active_tools": valid_tools})
                else:
                    # LLM selects tools based on query
                    # IMPORTANT: Exclude custom tools from LLM auto-selection.
                    # Custom tools (slug starts with "custom_") only run when
                    # explicitly selected by the user via active_tools.
                    system_tools = [t for t in tools if not getattr(t, 'name', '').startswith('custom_')]

                    conversation_history = getattr(mcp_context, "history", None) or []
                    conversation_summary = getattr(mcp_context, "summary_memory", None) or ""

                    # Extract document filenames from request (sent by frontend)
                    document_filenames = getattr(request, 'document_filenames', None) or []

                    selection = await asyncio.wait_for(
                        self.tool_selector.select_tool(query, system_tools,
                            conversation_history=conversation_history, conversation_summary=conversation_summary,
                            config=getattr(mcp_context, "langchain_config", None), business_id=business_id,
                            session_id=mcp_context.session_id, conversation_id=mcp_context.conversation_id,
                            domain=domain, document_filenames=document_filenames),
                        timeout=30.0  # 30s max for tool selection LLM call
                    )

                    selection_message = selection.get("selection_message")
                    tool_calls = selection.get("tool_calls", [])

                # ─── DEDUP: Collapse identical tool calls ────────────────
                # LLM sometimes returns the same tool 5x with identical args.
                # No sane scenario needs that — collapse to 1 call per unique (name, args).
                if len(tool_calls) > 1:
                    seen = set()
                    deduped = []
                    for tc in tool_calls:
                        key = (tc.get("name"), json.dumps(tc.get("args", {}), sort_keys=True))
                        if key not in seen:
                            seen.add(key)
                            deduped.append(tc)
                    if len(deduped) < len(tool_calls):
                        logger.info(f"Deduped tool calls: {len(tool_calls)} → {len(deduped)}",
                            extra={"business_id": business_id,
                                   "original": [tc.get("name") for tc in tool_calls],
                                   "deduped": [tc.get("name") for tc in deduped]})
                        tool_calls = deduped

                logger.info("Tools selected",
                    extra={"business_id": business_id, "selected_count": len(tool_calls),
                        "selected_tools": [tc.get("name") for tc in tool_calls] if tool_calls else [],
                        "selection_mode": "active_tools" if active_tools else "llm",
                        "has_filters": bool(request_filters)})

                # Inject request-level filters (e.g. document_id) into tool call args
                # This ensures filters flow through to MCP tool handlers
                if request_filters:
                    for tc in tool_calls:
                        if tc.get("args") is None:
                            tc["args"] = {}
                        tc["args"].update(request_filters)

                # ─────────────────────────────────────────────────────────────
                # STEP 3: Execute selected tools
                # ─────────────────────────────────────────────────────────────
                tool_result_messages = await self.tool_executor.execute(tool_calls, tools,
                    config=getattr(mcp_context, "langchain_config", None), business_id=business_id,
                    session_id=mcp_context.session_id, conversation_id=mcp_context.conversation_id, )

                # ─── FALLBACK: If all results empty and document_search wasn't tried ───
                # When the LLM picks the wrong tool (e.g., document_analyzer without a doc_id)
                # and gets nothing back, try document_search as a safety net.
                # One retry, not a chain — keeps it simple.
                called_tool_names = {tc.get("name") for tc in tool_calls}
                all_empty = all(
                    not msg.content or msg.content.strip() in ("", "{}", "null", "None", "No results found")
                    for msg in tool_result_messages
                ) if tool_result_messages else True

                if all_empty and "document_search" not in called_tool_names and not active_tools:
                    import uuid
                    logger.info("All tool results empty — falling back to document_search",
                        extra={"business_id": business_id, "original_tools": list(called_tool_names)})
                    fallback_calls = [{"name": "document_search", "args": {"query": query}, "id": str(uuid.uuid4())}]
                    fallback_results = await self.tool_executor.execute(fallback_calls, tools,
                        config=getattr(mcp_context, "langchain_config", None), business_id=business_id,
                        session_id=mcp_context.session_id, conversation_id=mcp_context.conversation_id, )
                    if fallback_results:
                        tool_result_messages = fallback_results
                        tool_calls = fallback_calls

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