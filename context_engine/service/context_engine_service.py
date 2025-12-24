# context_engine/service/context_engine_service.py

import logging
import time
from typing import Dict

from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import HumanMessage

from context_engine.client.mcp.client import MCPClient
from context_engine.fusion.prompt_builder import PromptBuilder
from context_engine.memory.context_loader import ContextLoader
from context_engine.memory.parallel_context_loader import ParallelLoadResult
from context_engine.memory.persistence_coordinator import PersistenceCoordinator
from context_engine.models.mcp_context import MCPContext
from context_engine.models.request import Request

logger = logging.getLogger(__name__)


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
            persistence_coordinator: PersistenceCoordinator, llm_model: BaseLanguageModel, parallel_loader=None,
            performance_metrics=None, smart_context_manager=None, ):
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
            parallel_loader: Optional ParallelContextLoader for concurrent loading (default: None)
            performance_metrics: Optional PerformanceMetrics for metrics collection (default: None)
            smart_context_manager: Optional SmartContextManager for context optimization (default: None)
        """
        self.mcp_client = mcp_client
        self.prompt_builder = prompt_builder
        self.context_loader = context_loader
        self.persistence_coordinator = persistence_coordinator
        self.llm_model = llm_model
        self.parallel_loader = parallel_loader
        self.performance_metrics = performance_metrics
        self.smart_context_manager = smart_context_manager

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
        trace_id = trace_id or "unknown"
        # Initialize timing tracking
        start_time = time.time()
        stage_timings = {"total_time": 0.0, "cache_check_time": 0.0, "memory_load_time": 0.0,
                         "tool_execution_time": 0.0, "context_optimization_time": 0.0, "llm_time": 0.0,
                         "persistence_time": 0.0, }
        cache_hit = False
        token_usage = {"input": 0, "output": 0, "total": 0}
        compression_ratio = None
        # Structured logging context
        log_context = {"trace_id": trace_id, "session_id": request.session_id, "business_id": request.business_id,
                       "conversation_id": request.conversation_id, }
        logger.info(f"[{trace_id}] Starting Context Engine request processing",
                    extra={**log_context, "query_length": len(request.query) if request.query else 0,
                           "debug_mode": request.debug, "parallel_loading_enabled": self.parallel_loader is not None, })

        # Memory loading - use parallel execution for optimal performance
        logger.info(f"[{trace_id}] Loading session memory and summaries in parallel",
                    extra={**log_context, "stage": "memory_loading"})

        # Track memory load time
        memory_load_start = time.time()

        # Execute parallel loading: business context + static memory loading + Session memory
        # Both operations involve I/O and can benefit from concurrent execution
        try:
            import asyncio
            parallel_task = self.parallel_loader.load_all(business_id=request.business_id,
                session_id=request.session_id, data_type=getattr(request, 'data_type', 'default'))
            session_memory_task = self.context_loader.load_session_context(business_id=request.business_id,
                session_id=request.session_id)

            # Wait for both to complete
            parallel_business_resource_result, (langchain_summary_memory, session_context) = await asyncio.gather(parallel_task, session_memory_task,
                return_exceptions=False)

            # Log parallel loading metrics
            logger.info(f"[{trace_id}] Parallel loading completed",
                extra={**log_context, "stage": "parallel_loading_complete", "load_times": parallel_business_resource_result.load_times,
                    "errors": parallel_business_resource_result.errors})

        except Exception as e:
            # Fallback to synchronous loading on any error
            logger.warning(f"[{trace_id}] Parallel loading failed, falling back to synchronous: {str(e)}",
                extra={**log_context, "error_type": type(e).__name__}, exc_info=True)

        # Record memory load time
        stage_timings["memory_load_time"] = time.time() - memory_load_start

        logger.info(f"[{trace_id}] Session memory loaded successfully",
                    extra={**log_context, "stage": "memory_loaded", "has_prior_context": session_context is not None,
                           "summary_length": len(
                               langchain_summary_memory.moving_summary_buffer) if langchain_summary_memory.moving_summary_buffer else 0,
                           "history_message_count": len(langchain_summary_memory.chat_memory.messages),
                           "load_time": stage_timings["memory_load_time"], })

        # Context assembly (resources + prompt only)
        logger.info(f"[{trace_id}] Assembling MCP context", extra={**log_context, "stage": "context_assembly"})
        mcp_context = MCPContext(request=request, session_id=request.session_id,
                                 conversation_id=request.conversation_id,
                                 history=[m for m in langchain_summary_memory.chat_memory.messages if
                                          isinstance(m, HumanMessage)],  # memory supplies history downstream
                                 summary_memory=langchain_summary_memory.moving_summary_buffer,
                                 resources=parallel_business_resource_result.resources if parallel_business_resource_result.resources else [])

        logger.info(f"[{trace_id}] MCP context assembled",
                    extra={**log_context, "stage": "context_assembled", "resource_count": len(mcp_context.resources), })

        # MCP tool stage (context-aware tool selection and execution)
        logger.info(f"[{trace_id}] Executing MCP tool selection and execution",
                    extra={**log_context, "stage": "tool_execution_start"})

        # Track tool execution time
        tool_exec_start = time.time()
        # Use async method to avoid blocking the event loop
        mcp_tool_call_result = await self.mcp_client.run_tools_async(mcp_context)
        stage_timings["tool_execution_time"] = time.time() - tool_exec_start

        logger.info(f"[{trace_id}] MCP tool execution completed",
                    extra={**log_context, "stage": "tool_execution_complete",
                           "tool_calls_count": len(mcp_tool_call_result.tool_calls) if mcp_tool_call_result.tool_calls else 0,
                           "has_selection_message": mcp_tool_call_result.selection_message is not None, "tool_result_count": len(
                            mcp_tool_call_result.tool_result_messages) if mcp_tool_call_result.tool_result_messages else 0, })

        logger.info(f"[{trace_id}] Building LLM prompt", extra={**log_context, "stage": "prompt_building"})

        # Track context optimization time (prompt building)
        context_opt_start = time.time()

        # Use await instead of asyncio.run() to avoid blocking the event loop
        final_assemble_messages = await self.prompt_builder.synthesize(mcp_context,
                                                        chat_history=langchain_summary_memory.chat_memory.messages,
                                                        selection_message=mcp_tool_call_result.selection_message,
                                                        tool_result_messages=mcp_tool_call_result.tool_result_messages,
                                                        summary_memory=langchain_summary_memory.moving_summary_buffer)

        stage_timings["context_optimization_time"] = time.time() - context_opt_start

        logger.info(f"[{trace_id}] Prompt built, invoking LLM", extra={**log_context, "stage": "llm_invocation_start",
                                                                       "message_count": len(
                                                                           final_assemble_messages) if final_assemble_messages else 0, })

        # Track LLM invocation time
        llm_start = time.time()

        # Use asyncio.to_thread to avoid blocking the event loop during LLM API call
        # This is critical as LLM invocations can take 1-5 seconds
        final_llm_resp = await asyncio.to_thread(self.llm_model.invoke, final_assemble_messages,
                                             config=getattr(mcp_context, "langchain_config", None))

        stage_timings["llm_time"] = time.time() - llm_start

        final_llm_resp_text = getattr(final_llm_resp, "content", str(final_llm_resp))

        # Track token usage if available
        if hasattr(final_llm_resp, "usage_metadata"):
            usage = final_llm_resp.usage_metadata
            token_usage["input"] = getattr(usage, "input_tokens", 0)
            token_usage["output"] = getattr(usage, "output_tokens", 0)
            token_usage["total"] = getattr(usage, "total_tokens", 0)

        logger.info(f"[{trace_id}] LLM invocation completed",
            extra={**log_context, "stage": "llm_invocation_complete", "response_length": len(final_llm_resp_text) if final_llm_resp_text else 0, })

        # Persist all data (session memory + business summaries) in parallel
        logger.info(f"[{trace_id}] Persisting session memory and business summaries",
            extra={**log_context, "stage": "persistence_start"})

        # Track persistence time
        persistence_start = time.time()

        # Use PersistenceCoordinator to handle all persistence in parallel
        persistence_result = await self.persistence_coordinator.persist_turn_async(business_id=request.business_id,
            session_id=request.session_id, user_query=request.query, ai_response=final_llm_resp_text,
            langchain_memory=langchain_summary_memory, mcp_context=mcp_context, session_context=session_context)

        stage_timings["persistence_time"] = time.time() - persistence_start

        logger.info(f"[{trace_id}] Persistence completed successfully",
            extra={**log_context, "stage": "persistence_complete", "persistence_result": persistence_result})

        # Calculate total time
        stage_timings["total_time"] = time.time() - start_time

        # Record metrics if metrics collector is available
        if self.performance_metrics:
            try:
                import asyncio

                asyncio.create_task(
                    self.performance_metrics.record_request(session_id=request.session_id, stage_timings=stage_timings,
                                                            cache_hit=cache_hit, token_usage=token_usage,
                                                            compression_ratio=compression_ratio))
            except Exception as e:
                logger.warning(f"[{trace_id}] Failed to record metrics: {e}")

        logger.info(f"[{trace_id}] Context Engine request processing completed successfully",
                    extra={**log_context, "stage": "complete", "response_length": len(final_llm_resp_text) if final_llm_resp_text else 0,
                           "total_time": stage_timings["total_time"], })
        return {"response": final_llm_resp_text, "response_mode": getattr(mcp_context, "response_mode", None),
                "debug_logs": mcp_tool_call_result.debug_logs if request.debug else [], }
