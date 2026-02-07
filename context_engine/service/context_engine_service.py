# context_engine/service/context_engine_service.py
"""
Context Engine Service - Main orchestration layer.

Organized into 3 clear phases:
1. PRE-LLM: Load context, assemble MCP context, execute tools, build prompt
2. LLM CALL: Invoke the language model
3. POST-LLM: Persist session memory and business summaries
"""

import asyncio
from typing import Dict, Tuple, Any

from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import HumanMessage

from context_engine.client.mcp.client import MCPClient
from context_engine.fusion.prompt_builder import PromptBuilder
from context_engine.memory.context_loader import ContextLoader
from context_engine.memory.persistence_coordinator import PersistenceCoordinator
from context_engine.models.mcp_context import MCPContext
from context_engine.models.request import Request
from context_engine.observability import TelemetryCoordinator
from shared_layer.logging import log_operation, StructuredLogger

logger = StructuredLogger.get_logger("context-engine")


class ContextEngineService:
    """
    Main orchestration service for the Context Engine.
    
    Request Flow:
    ┌─────────────────────────────────────────────────────────────┐
    │  PRE-LLM PHASE                                              │
    │  ├─ 1. Load Context (parallel)                              │
    │  │     ├─ Session memory from Redis                         │
    │  │     └─ Business resources from MongoDB                   │
    │  ├─ 2. Assemble MCP Context                                 │
    │  ├─ 3. Execute MCP Tools                                    │
    │  └─ 4. Build Prompt                                         │
    ├─────────────────────────────────────────────────────────────┤
    │  LLM PHASE                                                  │
    │  └─ 5. Invoke LLM                                           │
    ├─────────────────────────────────────────────────────────────┤
    │  POST-LLM PHASE (async, non-blocking)                       │
    │  └─ 6. Persist Turn                                         │
    │        ├─ Session memory → Redis                            │
    │        ├─ Rolling summary → Session metadata                │
    │        └─ Business summary → MongoDB (every N turns)        │
    └─────────────────────────────────────────────────────────────┘
    """

    def __init__(self, mcp_client: MCPClient, prompt_builder: PromptBuilder, context_loader: ContextLoader,
            persistence_coordinator: PersistenceCoordinator, llm_model: BaseLanguageModel,
            telemetry: TelemetryCoordinator, parallel_loader=None, smart_context_manager=None, ):
        """
        Initialize the Context Engine Service.
        
        Args:
            mcp_client: Client for MCP tool operations
            prompt_builder: Builder for assembling LLM prompts
            context_loader: Loader for session context (READ operations)
            persistence_coordinator: Coordinator for data persistence (WRITE operations)
            llm_model: Language model for generating responses
            telemetry: Telemetry coordinator for logging and metrics
            parallel_loader: Optional loader for concurrent context loading
            smart_context_manager: Optional manager for context optimization
        """
        self.mcp_client = mcp_client
        self.prompt_builder = prompt_builder
        self.context_loader = context_loader
        self.persistence_coordinator = persistence_coordinator
        self.llm_model = llm_model
        self.telemetry = telemetry
        self.parallel_loader = parallel_loader
        self.smart_context_manager = smart_context_manager

    # ═══════════════════════════════════════════════════════════════════════════
    # MAIN ENTRY POINT
    # ═══════════════════════════════════════════════════════════════════════════

    @log_operation(component="ContextEngineService")
    async def process_request(self, request: Request, trace_id: str = None) -> Dict:
        """
        Process an incoming request through the Context Engine.
        
        Args:
            request: The incoming request containing query and metadata
            trace_id: Optional trace ID for request tracking
            
        Returns:
            Dictionary containing response, response_mode, and optional debug logs
        """
        with self.telemetry.track_request(request, trace_id=trace_id) as tracker:
            try:
                # ───────────────────────────────────────────────────────────────
                # PRE-LLM PHASE
                # ───────────────────────────────────────────────────────────────

                pre_llm_result = await self._pre_llm_phase(request, tracker)

                # ───────────────────────────────────────────────────────────────
                # LLM PHASE
                # ───────────────────────────────────────────────────────────────

                llm_response, token_usage = await self._llm_phase(pre_llm_result["final_messages"],
                    pre_llm_result["mcp_context"], tracker)

                # ───────────────────────────────────────────────────────────────
                # POST-LLM PHASE (async, non-blocking)
                # ───────────────────────────────────────────────────────────────
                # Persistence runs in background via asyncio.create_task
                # User gets response immediately, eventual consistency trade-off accepted
                await self._post_llm_phase(request=request, llm_response=llm_response,
                    langchain_memory=pre_llm_result["langchain_memory"], mcp_context=pre_llm_result["mcp_context"],
                    session_context=pre_llm_result["session_context"], tracker=tracker)

                # ───────────────────────────────────────────────────────────────
                # RETURN RESPONSE
                # ───────────────────────────────────────────────────────────────

                tracker.complete(response=llm_response, status="success",
                    metadata={"response_mode": getattr(pre_llm_result["mcp_context"], "response_mode", None)})

                return {"response": llm_response,
                    "response_mode": getattr(pre_llm_result["mcp_context"], "response_mode", None),
                    "debug_logs": pre_llm_result["debug_logs"] if request.debug else []}

            except Exception as e:
                tracker.log_error(e, stage="request_processing")
                tracker.complete(status="error")
                raise

    # ═══════════════════════════════════════════════════════════════════════════
    # PRE-LLM PHASE
    # ═══════════════════════════════════════════════════════════════════════════

    async def _pre_llm_phase(self, request: Request, tracker) -> Dict[str, Any]:
        """
        PRE-LLM PHASE: Prepare everything needed before calling the LLM.
        
        Steps:
        1. Load context (session memory + business resources) in parallel
        2. Assemble MCP context
        3. Execute MCP tools
        4. Build final prompt messages
        
        Args:
            request: The incoming request
            tracker: Telemetry tracker
            
        Returns:
            Dictionary containing all data needed for LLM call and post-processing
        """
        # Step 1: Load Context (Parallel)
        langchain_memory, session_context, business_resources = await self._load_context(request, tracker)

        # Step 2: Assemble MCP Context
        mcp_context = self._assemble_mcp_context(request, langchain_memory, business_resources, tracker)

        # Step 3: Execute MCP Tools
        tool_result = await self._execute_tools(mcp_context, tracker)

        # Step 4: Build Prompt
        final_messages = await self._build_prompt(mcp_context, langchain_memory, tool_result, tracker)

        return {"final_messages": final_messages, "mcp_context": mcp_context, "langchain_memory": langchain_memory,
            "session_context": session_context, "debug_logs": tool_result.debug_logs if tool_result.debug_logs else []}

    async def _load_context(self, request: Request, tracker) -> Tuple:
        """
        Step 1: Load session memory and business resources in parallel.
        
        Uses return_exceptions=True for graceful degradation - if one source
        fails, we still get data from the other.
        
        Returns:
            Tuple of (langchain_memory, session_context, parallel_result)
        """
        tracker.start_stage("context_loading")
        data_type = getattr(request, 'data_type', 'general')

        # Both tasks run concurrently via asyncio.gather
        business_resources_task = self.parallel_loader.load_all(
            business_id=request.business_id,
            session_id=request.session_id,
            data_type=data_type
        )
        session_memory_task = self.context_loader.load_session_context(
            business_id=request.business_id,
            session_id=request.session_id,
            data_type=data_type  # Pass data_type for MongoDB restoration
        )
        
        # return_exceptions=True: If one fails, we still get the other
        results = await asyncio.gather(
            business_resources_task,
            session_memory_task,
            return_exceptions=True
        )
        
        business_resources = results[0]
        session_result = results[1]
        
        # Handle business_resources failure
        if isinstance(business_resources, Exception):
            logger.error(f"Failed to load business resources: {business_resources}",
                extra={"business_id": request.business_id, "error": str(business_resources)})
            # Create empty result to continue
            from context_engine.models.context_loading import ParallelLoadResult
            business_resources = ParallelLoadResult(errors=[str(business_resources)])
        
        # Handle session memory failure
        if isinstance(session_result, Exception):
            logger.error(f"Failed to load session memory: {session_result}",
                extra={"business_id": request.business_id, "session_id": request.session_id})
            # Create empty memory to continue (new conversation)
            from langchain.memory import ConversationSummaryBufferMemory
            from context_engine.memory.langchain_history_adapter import LCMessageHistoryAdapter
            history_adapter = LCMessageHistoryAdapter(
                store=self.context_loader.store,
                business_id=request.business_id,
                session_id=request.session_id
            )
            langchain_memory = ConversationSummaryBufferMemory(
                llm=self.context_loader.language_model,
                chat_memory=history_adapter,
                return_messages=True,
                max_token_limit=1600
            )
            session_context = None
        else:
            langchain_memory, session_context = session_result

        tracker.end_stage("context_loading", metadata={
            "has_prior_context": session_context is not None,
            "summary_length": len(langchain_memory.moving_summary_buffer) if langchain_memory.moving_summary_buffer else 0,
            "history_message_count": len(langchain_memory.chat_memory.messages),
            "resource_count": len(business_resources.business_resources) if business_resources.business_resources else 0,
            "load_errors": business_resources.errors
        })

        return langchain_memory, session_context, business_resources

    def _assemble_mcp_context(self, request: Request, langchain_memory, business_resources, tracker) -> MCPContext:
        """
        Step 2: Assemble the MCP context from loaded data.
        
        Returns:
            MCPContext object ready for tool execution
        """
        tracker.start_stage("context_assembly")

        mcp_context = MCPContext(
            request=request,
            session_id=request.session_id,
            conversation_id=request.conversation_id,
            history=[m for m in langchain_memory.chat_memory.messages if isinstance(m, HumanMessage)],
            summary_memory=langchain_memory.moving_summary_buffer,
            resources=business_resources.business_resources if business_resources.business_resources else []
        )

        tracker.end_stage("context_assembly", metadata={"resource_count": len(mcp_context.resources)})

        return mcp_context

    async def _execute_tools(self, mcp_context: MCPContext, tracker):
        """
        Step 3: Execute MCP tools based on user query.
        
        Returns:
            ToolStageResult with tool calls and results
        """
        tracker.start_stage("tool_execution")

        tool_result = await self.mcp_client.run_tools_async(mcp_context)

        tracker.end_stage("tool_execution",
                          metadata={"tool_calls_count": len(tool_result.tool_calls) if tool_result.tool_calls else 0,
                              "has_selection_message": tool_result.selection_message is not None,
                              "tool_result_count": len(
                                  tool_result.tool_result_messages) if tool_result.tool_result_messages else 0})

        return tool_result

    async def _build_prompt(self, mcp_context: MCPContext, langchain_memory, tool_result, tracker):
        """
        Step 4: Build the final prompt messages for LLM.
        
        Returns:
            List of messages ready for LLM invocation
        """
        tracker.start_stage("prompt_building")

        final_messages = await self.prompt_builder.synthesize(mcp_context,
            chat_history=langchain_memory.chat_memory.messages, selection_message=tool_result.selection_message,
            tool_result_messages=tool_result.tool_result_messages,
            summary_memory=langchain_memory.moving_summary_buffer)

        tracker.end_stage("prompt_building", metadata={"message_count": len(final_messages) if final_messages else 0})

        return final_messages

    # ═══════════════════════════════════════════════════════════════════════════
    # LLM PHASE
    # ═══════════════════════════════════════════════════════════════════════════

    async def _llm_phase(self, messages, mcp_context: MCPContext, tracker, 
                         llm_timeout_seconds: int = 60) -> Tuple[str, Dict]:
        """
        LLM PHASE: Invoke the language model.
        
        Args:
            messages: Final prompt messages
            mcp_context: MCP context (for config)
            tracker: Telemetry tracker
            llm_timeout_seconds: Timeout for LLM invocation (default: 60s)
            
        Returns:
            Tuple of (response_text, token_usage)
        """
        tracker.start_stage("llm_invocation")

        # Invoke LLM with timeout (run in thread to not block event loop)
        try:
            llm_response = await asyncio.wait_for(
                asyncio.to_thread(
                    self.llm_model.invoke, 
                    messages,
                    config=getattr(mcp_context, "langchain_config", None)
                ),
                timeout=llm_timeout_seconds
            )
        except asyncio.TimeoutError:
            logger.error(f"LLM invocation timed out after {llm_timeout_seconds}s",
                extra={"timeout_seconds": llm_timeout_seconds})
            tracker.end_stage("llm_invocation", metadata={"error": "timeout"})
            raise TimeoutError(f"LLM invocation timed out after {llm_timeout_seconds}s")

        # Extract response text (ensure never None)
        response_text = getattr(llm_response, "content", str(llm_response)) or ""

        # Extract token usage
        token_usage = self._extract_token_usage(llm_response)
        tracker.record_metric("token_usage", token_usage)

        tracker.end_stage("llm_invocation", metadata={"response_length": len(response_text) if response_text else 0,
            "token_usage": token_usage})

        return response_text, token_usage

    def _extract_token_usage(self, llm_response) -> Dict[str, int]:
        """Extract token usage from LLM response."""
        token_usage = {"input": 0, "output": 0, "total": 0}

        if hasattr(llm_response, "usage_metadata"):
            usage = llm_response.usage_metadata
            token_usage["input"] = getattr(usage, "input_tokens", 0)
            token_usage["output"] = getattr(usage, "output_tokens", 0)
            token_usage["total"] = getattr(usage, "total_tokens", 0)

        return token_usage

    # ═══════════════════════════════════════════════════════════════════════════
    # POST-LLM PHASE
    # ═══════════════════════════════════════════════════════════════════════════

    async def _post_llm_phase(self, request: Request, llm_response: str, langchain_memory, mcp_context: MCPContext,
            session_context, tracker) -> None:
        """
        POST-LLM PHASE: Persist data asynchronously (non-blocking).
        
        This runs in the background after response is returned to user.
        Accepts eventual consistency trade-off for better UX.
        
        Persists:
        - Session memory → Redis
        - Rolling summary → Session metadata
        - Business summary → MongoDB (every N turns)
        """
        tracker.start_stage("persistence_scheduled")

        # Fire and forget - persistence happens after response is returned
        asyncio.create_task(
            self._persist_turn_background(business_id=request.business_id, session_id=request.session_id,
                user_query=request.query, ai_response=llm_response, langchain_memory=langchain_memory,
                mcp_context=mcp_context, session_context=session_context))

        tracker.end_stage("persistence_scheduled", metadata={"async": True})

    async def _persist_turn_background(self, business_id: str, session_id: str, user_query: str, ai_response: str,
            langchain_memory, mcp_context, session_context, 
            persistence_timeout_seconds: int = 30) -> None:
        """
        Background task for persisting turn data.
        
        Runs after HTTP response is returned to user.
        Logs errors but doesn't raise (user already got response).
        Has timeout to prevent zombie tasks from accumulating.
        """
        try:
            persistence_result = await asyncio.wait_for(
                self.persistence_coordinator.persist_turn_async(
                    business_id=business_id,
                    session_id=session_id, 
                    user_query=user_query, 
                    ai_response=ai_response,
                    langchain_memory=langchain_memory, 
                    mcp_context=mcp_context, 
                    session_context=session_context
                ),
                timeout=persistence_timeout_seconds
            )

            logger.info(f"Background persistence completed for session {session_id}",
                extra={"business_id": business_id, "session_id": session_id,
                    "timings": persistence_result.get("timings", {}),
                    "compression_applied": persistence_result.get("compression_applied", False),
                    "rollup_applied": persistence_result.get("rollup_applied", False)})
        except asyncio.TimeoutError:
            logger.warning(f"Background persistence timed out for session {session_id}",
                extra={"business_id": business_id, "session_id": session_id, 
                    "timeout_seconds": persistence_timeout_seconds})
        except Exception as e:
            # Log but don't raise - user already got their response
            logger.error(f"Background persistence failed for session {session_id}: {str(e)}",
                extra={"business_id": business_id, "session_id": session_id, "error_type": type(e).__name__},
                exc_info=True)
