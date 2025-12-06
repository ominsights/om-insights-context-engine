# context_engine/service/context_engine_service.py

import logging
from typing import Dict
from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import HumanMessage

from context_engine.client.mcp.client import MCPClient
from context_engine.fusion.prompt_builder import PromptBuilder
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
    - Loading and managing session memory and business summaries
    - Assembling MCP context with resources
    - Executing MCP tool selection and execution
    - Building LLM prompts with context and tool results
    - Invoking the LLM to generate responses
    - Persisting session memory and updating long-term summaries
    
    The service acts as the business logic layer, orchestrating between
    memory management, MCP client operations, prompt building, and LLM invocation.
    """
    
    def __init__(
        self,
        mcp_client: MCPClient,
        prompt_builder: PromptBuilder,
        resource_loader: ResourceLoader,
        session_memory_store: SessionMemoryStore,
        summary_store: BusinessSummaryStore,
        llm_model: BaseLanguageModel,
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
        """
        self.mcp_client = mcp_client
        self.prompt_builder = prompt_builder
        self.resource_loader = resource_loader
        self.session_memory_store = session_memory_store
        self.summary_store = summary_store
        self.llm_model = llm_model

    def process_request(self, request: Request, trace_id: str = None) -> Dict:
        """
        Process an incoming request through the Context Engine.
        
        Args:
            request: The incoming request containing query and metadata
            trace_id: Optional trace ID for request tracking across layers
            
        Returns:
            Dictionary containing response, response_mode, and optional debug logs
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
            f"[{trace_id}] Starting Context Engine request processing",
            extra={
                **log_context,
                "query_length": len(request.query) if request.query else 0,
                "debug_mode": request.debug,
            }
        )
        
        # Memory (build + seed)
        logger.info(
            f"[{trace_id}] Loading session memory and summaries",
            extra={**log_context, "stage": "memory_loading"}
        )
        memory_coordinator = MemoryCoordinator(self.session_memory_store, self.llm_model, max_token_limit=400)
        langchain_summary_memory, context = memory_coordinator.build(business_id=request.business_id, session_id=request.session_id)
        
        logger.info(
            f"[{trace_id}] Session memory loaded successfully",
            extra={
                **log_context,
                "stage": "memory_loaded",
                "has_prior_context": context is not None,
                "summary_length": len(langchain_summary_memory.moving_summary_buffer) if langchain_summary_memory.moving_summary_buffer else 0,
                "history_message_count": len(langchain_summary_memory.chat_memory.messages),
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
        tool_stage = self.mcp_client.run_tools(mcp_context)
        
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
        messages = self.prompt_builder.synthesize(
            mcp_context,
            chat_history=langchain_summary_memory.chat_memory.messages,
            selection_message=tool_stage.selection_message,
            tool_result_messages=tool_stage.tool_result_messages,
            summary_memory=langchain_summary_memory.moving_summary_buffer
        )
        
        logger.info(
            f"[{trace_id}] Prompt built, invoking LLM",
            extra={
                **log_context,
                "stage": "llm_invocation_start",
                "message_count": len(messages) if messages else 0,
            }
        )

        final_resp = self.llm_model.invoke(
            messages,
            config=getattr(mcp_context, "langchain_config", None),
        )
        text = getattr(final_resp, "content", str(final_resp))
        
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
        
        logger.info(
            f"[{trace_id}] Long-term summaries updated successfully",
            extra={**log_context, "stage": "summary_update_complete"}
        )

        logger.info(
            f"[{trace_id}] Context Engine request processing completed successfully",
            extra={
                **log_context,
                "stage": "complete",
                "response_length": len(text) if text else 0,
            }
        )
        return {
            "response": text,
            "response_mode": getattr(mcp_context, "response_mode", None),
            "debug_logs": tool_stage.debug_logs if request.debug else [],
        }