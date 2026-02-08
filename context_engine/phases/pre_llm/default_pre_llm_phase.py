# context_engine/phases/pre_llm/default_pre_llm_phase.py
"""
Default Pre-LLM Phase Implementation.

Orchestrates the pre-LLM processing pipeline with injectable sub-components:
1. Context Loading (ContextLoaderProtocol, ParallelLoaderProtocol)
2. MCP Context Assembly (MCPContextAssemblerProtocol)
3. Tool Execution (ToolExecutorProtocol)
4. Prompt Building (PromptBuilderProtocol)
"""

import asyncio
from typing import Any, Tuple

from context_engine.core.interfaces import (ContextLoaderProtocol, ParallelLoaderProtocol, ToolExecutorProtocol,
                                            PromptBuilderProtocol, )
from context_engine.core.phases import PreLLMPhaseProtocol, MCPContextAssemblerProtocol
from context_engine.models.phase_results import PreLLMResult
from context_engine.models.request import Request
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine")


class DefaultPreLLMPhase(PreLLMPhaseProtocol):
    """
    Default implementation of pre-LLM phase.
    
    All sub-components are injectable for extensibility:
    - context_loader: Loads session memory from Redis
    - parallel_loader: Loads business resources from MongoDB
    - mcp_assembler: Assembles MCPContext from loaded data
    - tool_executor: Executes MCP tools based on query
    - prompt_builder: Builds final prompt messages
    
    To extend (decorator pattern):
        class CachedPreLLMPhase(PreLLMPhaseProtocol):
            def __init__(self, base: PreLLMPhaseProtocol, cache: SemanticCache):
                self.base = base
                self.cache = cache
            
            async def execute(self, request, tracker) -> PreLLMResult:
                cached = await self.cache.get(request.query)
                if cached:
                    return cached
                result = await self.base.execute(request, tracker)
                await self.cache.set(request.query, result)
                return result
    """

    def __init__(self, context_loader: ContextLoaderProtocol, parallel_loader: ParallelLoaderProtocol,
                 mcp_assembler: MCPContextAssemblerProtocol, tool_executor: ToolExecutorProtocol,
                 prompt_builder: PromptBuilderProtocol, ):
        """
        Initialize pre-LLM phase with injectable components.
        
        Args:
            context_loader: Loads session context from Redis
            parallel_loader: Loads business resources in parallel
            mcp_assembler: Assembles MCPContext from components
            tool_executor: Executes MCP tools
            prompt_builder: Builds final prompt messages
        """
        self.context_loader = context_loader
        self.parallel_loader = parallel_loader
        self.mcp_assembler = mcp_assembler
        self.tool_executor = tool_executor
        self.prompt_builder = prompt_builder

    async def execute(self, request: Request, tracker: Any) -> PreLLMResult:
        """
        Execute pre-LLM phase.
        
        Pipeline:
        1. Load context (session + business) in parallel
        2. Assemble MCP context
        3. Execute MCP tools
        4. Build final prompt
        
        Args:
            request: The incoming Request object
            tracker: Telemetry tracker for observability
            
        Returns:
            PreLLMResult with messages, context, memory, and debug logs
            
        Raises:
            ContextLoadingError: If context loading fails critically
        """
        # Step 1: Load Context (Parallel)
        langchain_memory, session_context, business_resources = await self._load_context(request, tracker)

        # Step 2: Assemble MCP Context
        mcp_context = self.mcp_assembler.assemble(request, langchain_memory, business_resources, tracker)

        # Step 3: Execute MCP Tools
        tool_result = await self._execute_tools(mcp_context, tracker)

        # Step 4: Build Prompt
        final_messages = await self._build_prompt(mcp_context, langchain_memory, tool_result, tracker)

        return PreLLMResult(final_messages=final_messages, mcp_context=mcp_context, langchain_memory=langchain_memory,
                            session_context=session_context,
                            debug_logs=tool_result.debug_logs if tool_result.debug_logs else [])

    async def _load_context(self, request: Request, tracker: Any) -> Tuple[Any, Any, Any]:
        """
        Load session memory and business resources in parallel.
        
        Uses return_exceptions=True for graceful degradation.
        """
        tracker.start_stage("context_loading")
        data_type = getattr(request, 'data_type', 'general')

        # Both tasks run concurrently
        business_resources_task = self.parallel_loader.load_all(business_id=request.business_id,
                                                                session_id=request.session_id, data_type=data_type)
        session_memory_task = self.context_loader.load_session_context(business_id=request.business_id,
                                                                       session_id=request.session_id,
                                                                       data_type=data_type)

        results = await asyncio.gather(business_resources_task, session_memory_task, return_exceptions=True)

        business_resources = results[0]
        session_result = results[1]

        # Handle business_resources failure
        if isinstance(business_resources, Exception):
            logger.error(f"Failed to load business resources: {business_resources}",
                         extra={"business_id": request.business_id, "error": str(business_resources)})
            from context_engine.models.context_loading import ParallelLoadResult
            business_resources = ParallelLoadResult(errors=[str(business_resources)])

        # Handle session memory failure
        if isinstance(session_result, Exception):
            logger.error(f"Failed to load session memory: {session_result}",
                         extra={"business_id": request.business_id, "session_id": request.session_id})
            langchain_memory = await self._create_fallback_memory(request)
            session_context = None
        else:
            langchain_memory, session_context = session_result

        tracker.end_stage("context_loading", metadata={"has_prior_context": session_context is not None,
                                                       "summary_length": len(
                                                           langchain_memory.moving_summary_buffer) if langchain_memory.moving_summary_buffer else 0,
                                                       "history_message_count": len(
                                                           langchain_memory.chat_memory.messages),
                                                       "resource_count": len(
                                                           business_resources.business_resources) if business_resources.business_resources else 0,
                                                       "load_errors": business_resources.errors if hasattr(
                                                           business_resources, 'errors') else []})

        return langchain_memory, session_context, business_resources

    async def _create_fallback_memory(self, request: Request) -> Any:
        """Create fallback memory when session loading fails."""
        from langchain.memory import ConversationSummaryBufferMemory
        from context_engine.memory.langchain_history_adapter import LCMessageHistoryAdapter

        history_adapter = LCMessageHistoryAdapter(store=self.context_loader.store, business_id=request.business_id,
                                                  session_id=request.session_id)
        return ConversationSummaryBufferMemory(llm=self.context_loader.language_model, chat_memory=history_adapter,
                                               return_messages=True, max_token_limit=1600)

    async def _execute_tools(self, mcp_context: Any, tracker: Any) -> Any:
        """Execute MCP tools based on user query."""
        tracker.start_stage("tool_execution")

        tool_result = await self.tool_executor.run_tools_async(mcp_context)

        tracker.end_stage("tool_execution",
                          metadata={"tool_calls_count": len(tool_result.tool_calls) if tool_result.tool_calls else 0,
                                    "has_selection_message": tool_result.selection_message is not None,
                                    "tool_result_count": len(
                                        tool_result.tool_result_messages) if tool_result.tool_result_messages else 0})

        return tool_result

    async def _build_prompt(self, mcp_context: Any, langchain_memory: Any, tool_result: Any, tracker: Any) -> Any:
        """Build final prompt messages for LLM."""
        tracker.start_stage("prompt_building")

        final_messages = await self.prompt_builder.synthesize(mcp_context,
                                                              chat_history=langchain_memory.chat_memory.messages,
                                                              selection_message=tool_result.selection_message,
                                                              tool_result_messages=tool_result.tool_result_messages,
                                                              summary_memory=langchain_memory.moving_summary_buffer)

        tracker.end_stage("prompt_building", metadata={"message_count": len(final_messages) if final_messages else 0})

        return final_messages
