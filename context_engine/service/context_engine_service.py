# context_engine/service/context_engine_service.py

import logging
import time
from typing import Dict, AsyncGenerator, Optional
from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import HumanMessage

from context_engine.client.mcp.client import MCPClient
from context_engine.fusion.prompt_builder import PromptBuilder
from context_engine.fusion.streaming_handler import StreamingResponseHandler
from context_engine.memory.business_memory.business_memory_store import BusinessSummaryStore
from context_engine.memory.memory_coordinator import MemoryCoordinator
from context_engine.memory.session_memory.session_memory_store import SessionMemoryStore
from context_engine.models.mcp_context import MCPContext
from context_engine.models.request import Request
from context_engine.resources.resource_loader import ResourceLoader

logger = logging.getLogger(__name__)


class ContextEngineService:
    """
    Main orchestration service for the Context Engine.
    
    This service coordinates the entire request processing lifecycle including:
    - Loading and managing session memory and business summaries (with parallel loading)
    - Assembling MCP context with resources
    - Executing MCP tool selection and execution
    - Building LLM prompts with context and tool results
    - Invoking the LLM to generate responses
    - Persisting session memory and updating long-term summaries
    
    The service acts as the business logic layer, orchestrating between
    memory management, MCP client operations, prompt building, and LLM invocation.
    
    Enhanced with parallel context loading to reduce latency by loading session memory,
    business summaries, and prefetched data concurrently.
    """
    
    def __init__(
        self,
        mcp_client: MCPClient,
        prompt_builder: PromptBuilder,
        resource_loader: ResourceLoader,
        session_memory_store: SessionMemoryStore,
        summary_store: BusinessSummaryStore,
        llm_model: BaseLanguageModel,
        parallel_loader=None,  # Optional parallel loader for enhanced performance
        streaming_handler: Optional[StreamingResponseHandler] = None,  # Optional streaming handler
        performance_metrics=None,  # Optional performance metrics collector
        intelligent_compressor=None,  # Optional intelligent memory compressor
        smart_context_manager=None,  # Optional smart context manager
    ):
        """
        Initialize the Context Engine Service with required dependencies.
        
        Args:
            mcp_client: Client for MCP tool loading, selection, and execution
            prompt_builder: Builder for assembling LLM prompts from context
            resource_loader: Loader for static resources and context data
            session_memory_store: Store for short-term session memory (Redis or in-memory)
            summary_store: Store for long-term business summaries (MongoDB)
            llm_model: Language model for generating responses and summaries
            parallel_loader: Optional ParallelContextLoader for concurrent loading (default: None)
            streaming_handler: Optional StreamingResponseHandler for streaming responses (default: None)
            performance_metrics: Optional PerformanceMetrics for metrics collection (default: None)
            intelligent_compressor: Optional IntelligentMemoryCompressor for history compression (default: None)
            smart_context_manager: Optional SmartContextManager for context optimization (default: None)
        """
        self.mcp_client = mcp_client
        self.prompt_builder = prompt_builder
        self.resource_loader = resource_loader
        self.session_memory_store = session_memory_store
        self.summary_store = summary_store
        self.llm_model = llm_model
        self.parallel_loader = parallel_loader
        self.streaming_handler = streaming_handler or StreamingResponseHandler(llm_model)
        self.performance_metrics = performance_metrics
        self.intelligent_compressor = intelligent_compressor
        self.smart_context_manager = smart_context_manager

    def process_request(self, request: Request, trace_id: str = None) -> Dict:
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
        # Use "unknown" if trace_id is not provided
        trace_id = trace_id or "unknown"
        
        # Initialize timing tracking
        start_time = time.time()
        stage_timings = {
            "total_time": 0.0,
            "cache_check_time": 0.0,
            "memory_load_time": 0.0,
            "tool_execution_time": 0.0,
            "context_optimization_time": 0.0,
            "llm_time": 0.0,
            "persistence_time": 0.0,
        }
        cache_hit = False
        token_usage = {"input": 0, "output": 0, "total": 0}
        compression_ratio = None
        
        # Structured logging context
        log_context = {
            "trace_id": trace_id,
            "session_id": request.session_id,
            "business_id": request.business_id,
            "conversation_id": request.conversation_id,
        }
        
        logger.info(
            f"[{trace_id}] Starting Context Engine request processing",
            extra={
                **log_context,
                "query_length": len(request.query) if request.query else 0,
                "debug_mode": request.debug,
                "parallel_loading_enabled": self.parallel_loader is not None,
            }
        )
        
        # Memory loading - use parallel loader if available
        logger.info(
            f"[{trace_id}] Loading session memory and summaries",
            extra={**log_context, "stage": "memory_loading"}
        )
        
        # Track memory load time
        memory_load_start = time.time()
        
        # Initialize memory coordinator
        memory_coordinator = MemoryCoordinator(self.session_memory_store, self.llm_model, max_token_limit=400)
        
        # Use parallel loading if available, otherwise fall back to sequential
        if self.parallel_loader:
            # Parallel loading path
            import asyncio
            try:
                # Run parallel loading in async context
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    # If we're already in an async context, create a task
                    parallel_result = loop.run_until_complete(
                        self.parallel_loader.load_all(
                            business_id=request.business_id,
                            session_id=request.session_id,
                            query=request.query,
                            data_type=getattr(request, 'data_type', 'default')
                        )
                    )
                else:
                    # Create new event loop if needed
                    parallel_result = asyncio.run(
                        self.parallel_loader.load_all(
                            business_id=request.business_id,
                            session_id=request.session_id,
                            query=request.query,
                            data_type=getattr(request, 'data_type', 'default')
                        )
                    )
                
                # Extract results from parallel loading
                context = parallel_result.session_context
                
                # Build langchain memory from loaded context
                langchain_summary_memory, _ = memory_coordinator.build(
                    business_id=request.business_id,
                    session_id=request.session_id
                )
                
                # Log parallel loading metrics
                logger.info(
                    f"[{trace_id}] Parallel loading completed",
                    extra={
                        **log_context,
                        "stage": "parallel_loading_complete",
                        "load_times": parallel_result.load_times,
                        "errors": parallel_result.errors,
                        "prefetch_enabled": parallel_result.prefetched_context is not None,
                    }
                )
            except Exception as e:
                # Fall back to sequential loading on error
                logger.warning(
                    f"[{trace_id}] Parallel loading failed, falling back to sequential: {e}",
                    extra={**log_context, "error": str(e)}
                )
                langchain_summary_memory, context = memory_coordinator.build(
                    business_id=request.business_id,
                    session_id=request.session_id
                )
        else:
            # Sequential loading path (original behavior)
            langchain_summary_memory, context = memory_coordinator.build(
                business_id=request.business_id,
                session_id=request.session_id
            )
        
        # Record memory load time
        stage_timings["memory_load_time"] = time.time() - memory_load_start
        
        logger.info(
            f"[{trace_id}] Session memory loaded successfully",
            extra={
                **log_context,
                "stage": "memory_loaded",
                "has_prior_context": context is not None,
                "summary_length": len(langchain_summary_memory.moving_summary_buffer) if langchain_summary_memory.moving_summary_buffer else 0,
                "history_message_count": len(langchain_summary_memory.chat_memory.messages),
                "load_time": stage_timings["memory_load_time"],
            }
        )
        
        # Context assembly (resources + prompt only)
        logger.info(
            f"[{trace_id}] Assembling MCP context",
            extra={**log_context, "stage": "context_assembly"}
        )
        mcp_context = MCPContext(
            request=request,
            session_id=request.session_id,
            conversation_id=request.conversation_id,
            history=[m for m in langchain_summary_memory.chat_memory.messages if isinstance(m, HumanMessage)],  # memory supplies history downstream
            summary_memory=langchain_summary_memory.moving_summary_buffer
        )
        mcp_context.resources.extend(self.resource_loader.load_resources(request))
        
        logger.info(
            f"[{trace_id}] MCP context assembled",
            extra={
                **log_context,
                "stage": "context_assembled",
                "resource_count": len(mcp_context.resources),
            }
        )

        # MCP tool stage (MCP-only)
        logger.info(
            f"[{trace_id}] Executing MCP tool selection and execution",
            extra={**log_context, "stage": "tool_execution_start"}
        )
        
        # Track tool execution time
        tool_exec_start = time.time()
        tool_stage = self.mcp_client.run_tools(mcp_context)
        stage_timings["tool_execution_time"] = time.time() - tool_exec_start
        
        logger.info(
            f"[{trace_id}] MCP tool execution completed",
            extra={
                **log_context,
                "stage": "tool_execution_complete",
                "tool_calls_count": len(tool_stage.tool_calls) if tool_stage.tool_calls else 0,
                "has_selection_message": tool_stage.selection_message is not None,
                "tool_result_count": len(tool_stage.tool_result_messages) if tool_stage.tool_result_messages else 0,
            }
        )

        logger.info(
            f"[{trace_id}] Building LLM prompt",
            extra={**log_context, "stage": "prompt_building"}
        )
        
        # Import asyncio for running async synthesize method
        import asyncio
        
        # Track context optimization time (prompt building)
        context_opt_start = time.time()
        
        # Run the async synthesize method
        messages = asyncio.run(self.prompt_builder.synthesize(
            mcp_context,
            chat_history=langchain_summary_memory.chat_memory.messages,
            selection_message=tool_stage.selection_message,
            tool_result_messages=tool_stage.tool_result_messages,
            summary_memory=langchain_summary_memory.moving_summary_buffer
        ))
        
        stage_timings["context_optimization_time"] = time.time() - context_opt_start
        
        logger.info(
            f"[{trace_id}] Prompt built, invoking LLM",
            extra={
                **log_context,
                "stage": "llm_invocation_start",
                "message_count": len(messages) if messages else 0,
            }
        )

        # Track LLM invocation time
        llm_start = time.time()
        final_resp = self.llm_model.invoke(
            messages,
            config=getattr(mcp_context, "langchain_config", None),
        )
        stage_timings["llm_time"] = time.time() - llm_start
        
        text = getattr(final_resp, "content", str(final_resp))
        
        # Track token usage if available
        if hasattr(final_resp, "usage_metadata"):
            usage = final_resp.usage_metadata
            token_usage["input"] = getattr(usage, "input_tokens", 0)
            token_usage["output"] = getattr(usage, "output_tokens", 0)
            token_usage["total"] = getattr(usage, "total_tokens", 0)
        
        logger.info(
            f"[{trace_id}] LLM invocation completed",
            extra={
                **log_context,
                "stage": "llm_invocation_complete",
                "response_length": len(text) if text else 0,
            }
        )

        # Save memory (turn) + persist rolling summary
        logger.info(
            f"[{trace_id}] Persisting session memory",
            extra={**log_context, "stage": "memory_persistence_start"}
        )
        
        # Track persistence time
        persistence_start = time.time()
        
        memory_coordinator.after_turn(
            langchain_summary_memory,
            business_id=request.business_id,
            session_id=request.session_id,
            user_text=request.query,
            ai_text=text,
            context=context,
        )
        
        logger.info(
            f"[{trace_id}] Session memory persisted successfully",
            extra={**log_context, "stage": "memory_persistence_complete"}
        )

        # Long-term summaries
        logger.info(
            f"[{trace_id}] Updating long-term business summaries",
            extra={**log_context, "stage": "summary_update_start"}
        )
        mcp_context.response = text
        self.summary_store.update_summaries(mcp_context)
        
        stage_timings["persistence_time"] = time.time() - persistence_start
        
        logger.info(
            f"[{trace_id}] Long-term summaries updated successfully",
            extra={**log_context, "stage": "summary_update_complete"}
        )

        # Calculate total time
        stage_timings["total_time"] = time.time() - start_time
        
        # Record metrics if metrics collector is available
        if self.performance_metrics:
            try:
                import asyncio
                asyncio.create_task(
                    self.performance_metrics.record_request(
                        session_id=request.session_id,
                        stage_timings=stage_timings,
                        cache_hit=cache_hit,
                        token_usage=token_usage,
                        compression_ratio=compression_ratio
                    )
                )
            except Exception as e:
                logger.warning(f"[{trace_id}] Failed to record metrics: {e}")
        
        logger.info(
            f"[{trace_id}] Context Engine request processing completed successfully",
            extra={
                **log_context,
                "stage": "complete",
                "response_length": len(text) if text else 0,
                "total_time": stage_timings["total_time"],
            }
        )
        return {
            "response": text,
            "response_mode": getattr(mcp_context, "response_mode", None),
            "debug_logs": tool_stage.debug_logs if request.debug else [],
        }

    async def process_request_streaming(
        self,
        request: Request,
        trace_id: str = None
    ) -> AsyncGenerator[str, None]:
        """
        Process an incoming request with streaming response generation.
        
        This method follows the same pipeline as process_request but streams
        the LLM response as it's generated. The full response is still collected
        for memory persistence after streaming completes.
        
        Args:
            request: The incoming request containing query and metadata
            trace_id: Optional trace ID for request tracking across layers
            
        Yields:
            str: Response chunks as they're generated by the LLM
            
        Raises:
            Exception: If any stage of processing fails
        """
        # Use "unknown" if trace_id is not provided
        trace_id = trace_id or "unknown"
        
        # Structured logging context
        log_context = {
            "trace_id": trace_id,
            "session_id": request.session_id,
            "business_id": request.business_id,
            "conversation_id": request.conversation_id,
        }
        
        logger.info(
            f"[{trace_id}] Starting Context Engine streaming request processing",
            extra={
                **log_context,
                "query_length": len(request.query) if request.query else 0,
                "debug_mode": request.debug,
                "streaming_enabled": True,
            }
        )
        
        # Memory loading - use parallel loader if available
        logger.info(
            f"[{trace_id}] Loading session memory and summaries",
            extra={**log_context, "stage": "memory_loading"}
        )
        
        # Initialize memory coordinator
        memory_coordinator = MemoryCoordinator(
            self.session_memory_store,
            self.llm_model,
            max_token_limit=400
        )
        
        # Use parallel loading if available, otherwise fall back to sequential
        if self.parallel_loader:
            # Parallel loading path
            try:
                parallel_result = await self.parallel_loader.load_all(
                    business_id=request.business_id,
                    session_id=request.session_id,
                    query=request.query,
                    data_type=getattr(request, 'data_type', 'default')
                )
                
                # Extract results from parallel loading
                context = parallel_result.session_context
                
                # Build langchain memory from loaded context
                langchain_summary_memory, _ = memory_coordinator.build(
                    business_id=request.business_id,
                    session_id=request.session_id
                )
                
                logger.info(
                    f"[{trace_id}] Parallel loading completed",
                    extra={
                        **log_context,
                        "stage": "parallel_loading_complete",
                        "load_times": parallel_result.load_times,
                    }
                )
            except Exception as e:
                # Fall back to sequential loading on error
                logger.warning(
                    f"[{trace_id}] Parallel loading failed, falling back to sequential: {e}",
                    extra={**log_context, "error": str(e)}
                )
                langchain_summary_memory, context = memory_coordinator.build(
                    business_id=request.business_id,
                    session_id=request.session_id
                )
        else:
            # Sequential loading path
            langchain_summary_memory, context = memory_coordinator.build(
                business_id=request.business_id,
                session_id=request.session_id
            )
        
        logger.info(
            f"[{trace_id}] Session memory loaded successfully",
            extra={
                **log_context,
                "stage": "memory_loaded",
                "has_prior_context": context is not None,
            }
        )
        
        # Context assembly
        logger.info(
            f"[{trace_id}] Assembling MCP context",
            extra={**log_context, "stage": "context_assembly"}
        )
        mcp_context = MCPContext(
            request=request,
            session_id=request.session_id,
            conversation_id=request.conversation_id,
            history=[
                m for m in langchain_summary_memory.chat_memory.messages
                if isinstance(m, HumanMessage)
            ],
            summary_memory=langchain_summary_memory.moving_summary_buffer
        )
        mcp_context.resources.extend(self.resource_loader.load_resources(request))
        
        # MCP tool execution
        logger.info(
            f"[{trace_id}] Executing MCP tool selection and execution",
            extra={**log_context, "stage": "tool_execution_start"}
        )
        tool_stage = self.mcp_client.run_tools(mcp_context)
        
        logger.info(
            f"[{trace_id}] MCP tool execution completed",
            extra={**log_context, "stage": "tool_execution_complete"}
        )
        
        # Build prompt
        logger.info(
            f"[{trace_id}] Building LLM prompt",
            extra={**log_context, "stage": "prompt_building"}
        )
        
        messages = await self.prompt_builder.synthesize(
            mcp_context,
            chat_history=langchain_summary_memory.chat_memory.messages,
            selection_message=tool_stage.selection_message,
            tool_result_messages=tool_stage.tool_result_messages,
            summary_memory=langchain_summary_memory.moving_summary_buffer
        )
        
        logger.info(
            f"[{trace_id}] Prompt built, starting streaming LLM invocation",
            extra={
                **log_context,
                "stage": "llm_streaming_start",
                "message_count": len(messages) if messages else 0,
            }
        )
        
        # Stream response using streaming handler
        try:
            async for chunk in self.streaming_handler.stream_response(
                messages,
                config=getattr(mcp_context, "langchain_config", None)
            ):
                yield chunk
            
            # Get full response for persistence
            text = self.streaming_handler.get_collected_response()
            
            logger.info(
                f"[{trace_id}] LLM streaming completed",
                extra={
                    **log_context,
                    "stage": "llm_streaming_complete",
                    "response_length": len(text) if text else 0,
                }
            )
            
            # Persist memory after streaming completes
            logger.info(
                f"[{trace_id}] Persisting session memory",
                extra={**log_context, "stage": "memory_persistence_start"}
            )
            memory_coordinator.after_turn(
                langchain_summary_memory,
                business_id=request.business_id,
                session_id=request.session_id,
                user_text=request.query,
                ai_text=text,
                context=context,
            )
            
            logger.info(
                f"[{trace_id}] Session memory persisted successfully",
                extra={**log_context, "stage": "memory_persistence_complete"}
            )
            
            # Update long-term summaries
            logger.info(
                f"[{trace_id}] Updating long-term business summaries",
                extra={**log_context, "stage": "summary_update_start"}
            )
            mcp_context.response = text
            self.summary_store.update_summaries(mcp_context)
            
            logger.info(
                f"[{trace_id}] Long-term summaries updated successfully",
                extra={**log_context, "stage": "summary_update_complete"}
            )
            
            logger.info(
                f"[{trace_id}] Context Engine streaming request completed successfully",
                extra={
                    **log_context,
                    "stage": "complete",
                    "response_length": len(text) if text else 0,
                }
            )
            
        except GeneratorExit:
            # Client disconnected during streaming
            logger.warning(
                f"[{trace_id}] Client disconnected during streaming",
                extra={**log_context, "stage": "client_disconnect"}
            )
            # Still try to persist partial response if available
            partial_text = self.streaming_handler.get_collected_response()
            if partial_text:
                try:
                    memory_coordinator.after_turn(
                        langchain_summary_memory,
                        business_id=request.business_id,
                        session_id=request.session_id,
                        user_text=request.query,
                        ai_text=partial_text,
                        context=context,
                    )
                    logger.info(
                        f"[{trace_id}] Partial response persisted after disconnect",
                        extra={**log_context, "partial_length": len(partial_text)}
                    )
                except Exception as persist_error:
                    logger.error(
                        f"[{trace_id}] Failed to persist partial response: {persist_error}",
                        extra={**log_context}
                    )
            raise
            
        except Exception as e:
            logger.error(
                f"[{trace_id}] Error during streaming: {str(e)}",
                extra={
                    **log_context,
                    "error_type": type(e).__name__,
                    "stage": "streaming_error"
                }
            )
            raise
