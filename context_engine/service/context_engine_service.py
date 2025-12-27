# context_engine/service/context_engine_service.py

from typing import Dict

from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import HumanMessage

from context_engine.client.mcp.client import MCPClient
from context_engine.fusion.prompt_builder import PromptBuilder
from context_engine.memory.context_loader import ContextLoader
from context_engine.memory.persistence_coordinator import PersistenceCoordinator
from context_engine.models.mcp_context import MCPContext
from context_engine.models.request import Request
from context_engine.observability import TelemetryCoordinator
from shared_layer.logging import log_operation


class ContextEngineService:
    """
    Main orchestration service for the Context Engine.
    
    This service coordinates the entire request processing lifecycle including:
    - Loading session memory and business summaries (with parallel loading)
    - Assembling MCP context with resources
    - Executing MCP tool selection and execution
    - Building LLM prompts with context and tool results
    - Invoking the LLM to generate responses
    - Persisting session memory and updating long-term summaries (in parallel)
    
    The service acts as the business logic layer, orchestrating between
    context loading, MCP client operations, prompt building, LLM invocation,
    and persistence coordination.
    
    Architecture:
    - ContextLoader: Handles all READ operations (session memory, summaries, static resources of that business)
    - PersistenceCoordinator: Handles all WRITE operations (session memory, business summaries)
    - This separation enables parallel execution and clear separation of concerns
    """

    def __init__(self, mcp_client: MCPClient, prompt_builder: PromptBuilder, context_loader: ContextLoader,
                 persistence_coordinator: PersistenceCoordinator, llm_model: BaseLanguageModel,
                 telemetry: TelemetryCoordinator, parallel_loader=None, smart_context_manager=None, ):
        """
        Initialize the Context Engine Service with required dependencies.
        
        Service Layer Request Processing:
        1. LOAD PHASE (Parallel)
           ├─→ ContextLoader.load_session_context() → Returns LangChain memory + context
           └─→ ParallelLoader.load_all() → Returns business summaries + resources

        2. PROCESS PHASE
           ├─→ MCP Tool Selection & Execution
           ├─→ Prompt Building
           └─→ LLM Invocation

        3. PERSIST PHASE (Parallel)
           └─→ PersistenceCoordinator.persist_turn()
               ├─→ Session memory → Redis/in-memory
               ├─→ Rolling summaries → Session metadata
               └─→ Business summaries → MongoDB (if needed)
        
        Args:
            mcp_client: Client for MCP tool loading, selection, and execution
            prompt_builder: Builder for assembling LLM prompts from context
            context_loader: Loader for session context and memory (READ operations)
            persistence_coordinator: Coordinator for persisting all data (WRITE operations)
            llm_model: Language model for generating responses and summaries
            telemetry: Centralized telemetry coordinator for logging and metrics
            parallel_loader: Optional ParallelContextLoader for concurrent loading (default: None)
            smart_context_manager: Optional SmartContextManager for context optimization (default: None)
        """
        self.mcp_client = mcp_client
        self.prompt_builder = prompt_builder
        self.context_loader = context_loader
        self.persistence_coordinator = persistence_coordinator
        self.llm_model = llm_model
        self.telemetry = telemetry
        self.parallel_loader = parallel_loader
        self.smart_context_manager = smart_context_manager

    @log_operation(component="ContextEngineService")
    async def process_request(self, request: Request, trace_id: str = None) -> Dict:
        """
        Process an incoming request through the Context Engine.
        
        This method now supports parallel context loading when a parallel_loader is configured.
        When enabled, session memory and business summaries are loaded concurrently to reduce latency.
        
        Args:
            request: The incoming request containing query and metadata
            trace_id: Optional trace ID for request tracking across layers
            
        Returns:
            Dictionary containing response, response_mode, and optional debug logs
        """
        # Use centralized telemetry for tracking
        with self.telemetry.track_request(request, trace_id=trace_id) as tracker:
            try:
                # Phase 1: Parallel Context Loading
                tracker.start_stage("context_loading")

                import asyncio
                parallel_task = self.parallel_loader.load_all(business_id=request.business_id,
                                                              session_id=request.session_id,
                                                              data_type=getattr(request, 'data_type', 'default'))
                session_memory_task = self.context_loader.load_session_context(business_id=request.business_id,
                                                                               session_id=request.session_id)

                # Wait for both to complete
                parallel_business_resource_result, (langchain_summary_memory, session_context) = await asyncio.gather(
                    parallel_task, session_memory_task, return_exceptions=False)

                tracker.end_stage("context_loading", metadata={"has_prior_context": session_context is not None,
                                                               "summary_length": len(
                                                                   langchain_summary_memory.moving_summary_buffer) if langchain_summary_memory.moving_summary_buffer else 0,
                                                               "history_message_count": len(
                                                                   langchain_summary_memory.chat_memory.messages),
                                                               "resource_count": len(
                                                                   parallel_business_resource_result.business_resources) if parallel_business_resource_result.business_resources else 0,
                                                               "load_errors": parallel_business_resource_result.errors})

                # Phase 2: MCP Context Assembly
                tracker.start_stage("context_assembly")

                mcp_context = MCPContext(request=request, session_id=request.session_id,
                                         conversation_id=request.conversation_id,
                                         history=[m for m in langchain_summary_memory.chat_memory.messages if
                                                  isinstance(m, HumanMessage)],
                                         summary_memory=langchain_summary_memory.moving_summary_buffer,
                                         resources=parallel_business_resource_result.business_resources if parallel_business_resource_result.business_resources else [])

                tracker.end_stage("context_assembly", metadata={"resource_count": len(mcp_context.resources)})

                # Phase 3: MCP Tool Execution
                tracker.start_stage("tool_execution")

                mcp_tool_call_result = await self.mcp_client.run_tools_async(mcp_context)

                tracker.end_stage("tool_execution", metadata={
                    "tool_calls_count": len(mcp_tool_call_result.tool_calls) if mcp_tool_call_result.tool_calls else 0,
                    "has_selection_message": mcp_tool_call_result.selection_message is not None,
                    "tool_result_count": len(
                        mcp_tool_call_result.tool_result_messages) if mcp_tool_call_result.tool_result_messages else 0})

                # Phase 4: Prompt Building & Context Optimization
                tracker.start_stage("prompt_building")

                final_assemble_messages = await self.prompt_builder.synthesize(mcp_context,
                                                                               chat_history=langchain_summary_memory.chat_memory.messages,
                                                                               selection_message=mcp_tool_call_result.selection_message,
                                                                               tool_result_messages=mcp_tool_call_result.tool_result_messages,
                                                                               summary_memory=langchain_summary_memory.moving_summary_buffer)

                tracker.end_stage("prompt_building", metadata={
                    "message_count": len(final_assemble_messages) if final_assemble_messages else 0})

                # Phase 5: LLM Invocation
                tracker.start_stage("llm_invocation")

                final_llm_resp = await asyncio.to_thread(self.llm_model.invoke, final_assemble_messages,
                                                         config=getattr(mcp_context, "langchain_config", None))

                final_llm_resp_text = getattr(final_llm_resp, "content", str(final_llm_resp))

                # Track token usage
                token_usage = {"input": 0, "output": 0, "total": 0}
                if hasattr(final_llm_resp, "usage_metadata"):
                    usage = final_llm_resp.usage_metadata
                    token_usage["input"] = getattr(usage, "input_tokens", 0)
                    token_usage["output"] = getattr(usage, "output_tokens", 0)
                    token_usage["total"] = getattr(usage, "total_tokens", 0)

                tracker.record_metric("token_usage", token_usage)

                tracker.end_stage("llm_invocation",
                                  metadata={"response_length": len(final_llm_resp_text) if final_llm_resp_text else 0,
                                            "token_usage": token_usage})

                # Phase 6: Persistence (ASYNC - Don't block response)
                # Schedule persistence in background - user doesn't need to wait
                tracker.start_stage("persistence_scheduled")

                # Fire and forget - persistence happens after response is returned
                import asyncio
                asyncio.create_task(
                    self._persist_turn_background(business_id=request.business_id, session_id=request.session_id,
                        user_query=request.query, ai_response=final_llm_resp_text,
                        langchain_memory=langchain_summary_memory, mcp_context=mcp_context,
                        session_context=session_context))

                tracker.end_stage("persistence_scheduled", metadata={"async": True})

                # Complete request tracking
                tracker.complete(response=final_llm_resp_text, status="success",
                                 metadata={"response_mode": getattr(mcp_context, "response_mode", None)})

                return {"response": final_llm_resp_text, "response_mode": getattr(mcp_context, "response_mode", None),
                        "debug_logs": mcp_tool_call_result.debug_logs if request.debug else []}

            except Exception as e:
                # Log error and re-raise
                tracker.log_error(e, stage="request_processing")
                tracker.complete(status="error")
                raise

    async def _persist_turn_background(self, business_id: str, session_id: str, user_query: str, ai_response: str,
                                       langchain_memory, mcp_context, session_context):
        """
        Background task for persisting turn data without blocking HTTP response.
        
        This runs after the response is returned to the user, accepting eventual
        consistency trade-off for better user experience.
        """
        from shared_layer.logging import StructuredLogger
        logger = StructuredLogger.get_logger("context-engine")

        try:
            persistence_result = await self.persistence_coordinator.persist_turn_async(business_id=business_id,
                session_id=session_id, user_query=user_query, ai_response=ai_response,
                langchain_memory=langchain_memory, mcp_context=mcp_context, session_context=session_context)

            logger.info(f"Background persistence completed for session {session_id}",
                extra={"business_id": business_id, "session_id": session_id,
                    "timings": persistence_result.get("timings", {}),
                    "compression_applied": persistence_result.get("compression_applied", False),
                    "rollup_applied": persistence_result.get("rollup_applied", False)})
        except Exception as e:
            # Log but don't raise - user already got their response
            logger.error(f"Background persistence failed for session {session_id}: {str(e)}",
                extra={"business_id": business_id, "session_id": session_id, "error_type": type(e).__name__},
                exc_info=True)
