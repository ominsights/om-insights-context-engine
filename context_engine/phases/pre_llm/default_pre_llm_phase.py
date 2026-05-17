# context_engine/phases/pre_llm/default_pre_llm_phase.py
"""
Default Pre-LLM Phase Implementation.

Orchestrates the pre-LLM processing pipeline with injectable sub-components:
1. Context Loading (ContextLoaderProtocol, ParallelLoaderProtocol)
1.5. Context Plan Refinement (ContextPlanRefinerProtocol) — optional memory-aware query interpretation
2. MCP Context Assembly (MCPContextAssemblerProtocol)
3. Tool Execution (ToolExecutorProtocol)
4. Prompt Building (PromptBuilderProtocol)
"""

import asyncio
import json
from typing import Any, Optional, Tuple

from context_engine.client.mcp.protocols import ToolExecutorProtocol
from context_engine.fusion.protocols import (
	ActiveFocusResolverProtocol,
	ContextNeedsDetectorProtocol,
	ContextPlanRefinerProtocol,
	MCPContextAssemblerProtocol,
	PromptBuilderProtocol,
)
from context_engine.memory.context_loading.protocols import ContextLoaderProtocol, ParallelLoaderProtocol
from context_engine.models.execution_warning import WARN_SESSION_MEMORY_DEGRADED, WARN_KB_LOAD_FAILED
from context_engine.models.phase_results import PreLLMResult
from context_engine.models.context_strategy import ContextStrategyTrace
from context_engine.models.request import Request
from context_engine.phases.protocols import PreLLMPhaseProtocol
from context_engine.scope import trusted_document_filenames
from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("context-engine")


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
                 prompt_builder: PromptBuilderProtocol,
                 context_plan_refiner: Optional[ContextPlanRefinerProtocol] = None,
                 context_needs_detector: Optional[ContextNeedsDetectorProtocol] = None,
                 active_focus_resolver: Optional[ActiveFocusResolverProtocol] = None, ):
        """
        Initialize pre-LLM phase with injectable components.

        Args:
            context_loader: Loads session context from Redis
            parallel_loader: Loads business resources in parallel
            mcp_assembler: Assembles MCPContext from components
            tool_executor: Executes MCP tools
            prompt_builder: Builds final prompt messages
            context_plan_refiner: Optional LLM refiner for ambiguous context plans
            context_needs_detector: Optional detector for pre-load context decisions
        """
        self.context_loader=context_loader
        self.parallel_loader=parallel_loader
        self.mcp_assembler=mcp_assembler
        self.tool_executor=tool_executor
        self.prompt_builder=prompt_builder
        self.context_plan_refiner=context_plan_refiner
        self.context_needs_detector=context_needs_detector
        self.active_focus_resolver=active_focus_resolver

    async def execute(self, request: Request, tracker: Any) -> PreLLMResult:
        """
        Execute pre-LLM phase.

        Pipeline:
        1. Load context (session + business) in parallel
        1.5. Optionally refine ContextPlan and effective query using conversation context
        2. Assemble MCP context
        3. Execute MCP tools (using effective query when refinement is accepted)
        4. Build final prompt

        Args:
            request: The incoming Request object
            tracker: Telemetry tracker for observability

        Returns:
            PreLLMResult with messages, context, memory, and debug logs

        Raises:
            ContextLoadingError: If context loading fails critically
        """
        # Step 0.5: Detect optional context needs before expensive loaders run.
        context_needs=self._detect_context_needs(request, tracker)

        # Step 1: Load Context (Parallel)
        langchain_memory, session_context, business_resources=await self._load_context(request, tracker, context_needs)

        active_focus=self._resolve_active_focus(request, langchain_memory, tracker)

        # Step 1.5: Optional context-plan refinement + effective query.
        # Deterministic context_needs governs loading. This LLM call only refines
        # downstream interpretation and is gated to ambiguous queries.
        original_query=request.query
        has_explicit_tools = bool(getattr(request, 'active_tools', None))
        if not has_explicit_tools:
            context_needs=await self._refine_context_plan(request, context_needs, langchain_memory, active_focus, tracker)
            effective_query=getattr(context_needs, "effective_query", None) if context_needs else None
            if getattr(context_needs, "refinement_applied", False) and effective_query:
                request = request.model_copy(update={"query": effective_query})

        # Step 2: Assemble MCP Context
        mcp_context=self.mcp_assembler.assemble(request, langchain_memory, business_resources, tracker)
        mcp_context.context_strategy=ContextStrategyTrace.from_plan(context_needs)
        if active_focus:
            mcp_context.memory["active_focus"]=active_focus.model_dump()
            mcp_context.context_strategy.set_active_focus(active_focus)
        mcp_context.context_strategy.mark_actual(
            cross_session_loaded=bool(mcp_context.memory.get("previous_session_context")),
            kb_entries_loaded=self._count_kb_entries(getattr(mcp_context, "kb_context", None)),
            idempotency_key_present=bool(getattr(request, "idempotency_key", None) or (getattr(request, "metadata", None) or {}).get("idempotency_key")),
        )

        # Attach accepted interpretation metadata to MCPContext for observability and prompt enrichment.
        if context_needs and getattr(context_needs, "refinement_applied", False):
            mcp_context.memory["query_rewrite"] = (
                f"Original query: {getattr(context_needs, 'original_query', original_query)}\n"
                f"Effective query: {getattr(context_needs, 'effective_query', request.query)}\n"
                f"Intent: {getattr(context_needs, 'refinement_intent', context_needs.query_type)}"
            )

        # Step 3: Execute MCP Tools
        tool_result=await self._execute_tools(mcp_context, tracker)
        mcp_context.tool_results=list(getattr(tool_result, "tool_result_messages", None) or [])
        mcp_context.tool_metadata_by_name=getattr(tool_result, "tool_metadata_by_name", {}) or {}
        if getattr(mcp_context, "context_strategy", None):
            mcp_context.context_strategy.mark_actual(
                tool_calls_count=len(tool_result.tool_calls) if tool_result.tool_calls else 0,
                tool_result_count=len(tool_result.tool_result_messages) if tool_result.tool_result_messages else 0,
                tools_skipped=not bool(tool_result.tool_calls or tool_result.tool_result_messages),
            )
        mcp_context._tool_stage_summary=self._build_tool_stage_summary(request, mcp_context, tool_result)

        # Step 4: Build Prompt
        final_messages=await self._build_prompt(mcp_context, langchain_memory, tool_result, tracker)

        debug_logs = tool_result.debug_logs if tool_result.debug_logs else []
        if context_needs and context_needs.reasons and request.debug:
            debug_logs.append(f"Context needs: {', '.join(context_needs.reasons)}")
        if context_needs and getattr(context_needs, "refinement_applied", False):
            debug_logs.append(
                f"Context plan refined: '{getattr(context_needs, 'original_query', original_query)}' → "
                f"'{getattr(context_needs, 'effective_query', request.query)}' "
                f"(intent={getattr(context_needs, 'refinement_intent', context_needs.query_type)}, "
                f"confidence={getattr(context_needs, 'refinement_confidence', 0.0) or 0.0:.2f})"
            )
        if active_focus and request.debug:
            debug_logs.append(
                f"Active focus: source={active_focus.source}, type={active_focus.focus_type}, "
                f"document={active_focus.document_filename or active_focus.document_id or 'n/a'}, "
                f"confidence={active_focus.confidence:.2f}"
            )

        return PreLLMResult(final_messages=final_messages, mcp_context=mcp_context, langchain_memory=langchain_memory,
                            session_context=session_context, debug_logs=debug_logs)

    @staticmethod
    def _build_tool_stage_summary(request: Request, mcp_context: Any, tool_result: Any) -> dict:
        """Capture stable tool-stage facts for post-LLM analytics."""
        tool_calls=list(getattr(tool_result, "tool_calls", None) or [])
        selected_tools=[
            str(call.get("name", "")).strip()
            for call in tool_calls
            if str(call.get("name", "")).strip()
        ]
        warnings=list(getattr(tool_result, "execution_warnings", None) or [])
        strategy=getattr(mcp_context, "context_strategy", None)
        auto_inserted=list(getattr(getattr(strategy, "actual", None), "auto_inserted_tools", []) or [])
        retrieval_recovery_used=any(
            str(w.get("code", "")).strip() == "RETRIEVAL_RECOVERY_USED"
            for w in warnings
        )
        empty_tools=[]
        executed_tools=[]
        blocked_tools=[]
        for call, message in zip(tool_calls, getattr(tool_result, "tool_result_messages", None) or []):
            name=str(call.get("name", "")).strip()
            if DefaultPreLLMPhase._tool_result_is_blocked(message):
                if name:
                    blocked_tools.append(name)
                continue
            if name:
                executed_tools.append(name)
            if DefaultPreLLMPhase._tool_result_is_empty(message):
                if name:
                    empty_tools.append(name)
        return {
            "selected_tools": list(dict.fromkeys(selected_tools)),
            "executed_tools": list(dict.fromkeys(executed_tools)),
            "blocked_tools": list(dict.fromkeys(blocked_tools)),
            "tool_selection_source": (
                "user" if bool(getattr(request, "active_tools", None))
                else ("llm" if selected_tools else "none")
            ),
            "auto_inserted_tools": list(dict.fromkeys(auto_inserted)),
            "tools_empty_result": list(dict.fromkeys(empty_tools)),
            "retrieval_recovery_used": retrieval_recovery_used,
        }

    @staticmethod
    def _tool_result_is_empty(message: Any) -> bool:
        """Return True when a tool result contains no meaningful evidence."""
        content=getattr(message, "content", None)
        if not content or not str(content).strip():
            return True

        stripped=str(content).strip()
        if stripped in {"", "{}", "null", "None", "No results found", "[]"}:
            return True

        try:
            parsed=json.loads(stripped)
        except (json.JSONDecodeError, TypeError):
            return len(stripped) <= 20

        if isinstance(parsed, dict):
            if parsed.get("success") is False:
                return True
            if "raw_chunks" in parsed and not parsed["raw_chunks"]:
                return True
            data=parsed.get("data")
            if data is not None:
                if isinstance(data, dict) and "raw_chunks" in data and not data["raw_chunks"]:
                    return True
                if not data:
                    return True
            return False

    @staticmethod
    def _tool_result_is_blocked(message: Any) -> bool:
        content=getattr(message, "content", None)
        if not content:
            return False
        try:
            parsed=json.loads(str(content))
        except (json.JSONDecodeError, TypeError):
            return False
        return isinstance(parsed, dict) and parsed.get("success") is False and parsed.get("error_code") in {
            "EVIDENCE_SCOPE_REQUIRED",
            "TOOL_REQUIRED_ARTIFACT_MISSING",
        }

    def _detect_context_needs(self, request: Request, tracker: Any) -> Any:
        """Detect optional context needs before Step 5 loaders run."""
        if not self.context_needs_detector:
            return None

        tracker.start_stage("context_needs_detection")
        try:
            context_needs=self.context_needs_detector.detect(request)
            tracker.end_stage("context_needs_detection", metadata=context_needs.model_dump())
            return context_needs
        except Exception as e:
            logger.warning(f"Context needs detection failed, using minimal context: {e}")
            tracker.end_stage("context_needs_detection", metadata={"error": str(e)})
            return None

    async def _load_context(self, request: Request, tracker: Any, context_needs: Any = None) -> Tuple[Any, Any, Any]:
        """
        Load session memory and business resources in parallel.

        Uses return_exceptions=True for graceful degradation.
        """
        tracker.start_stage("context_loading")
        data_type=getattr(request, 'data_type', 'general')

        # Both tasks run concurrently
        business_resources_task=self.parallel_loader.load_all(request=request, context_needs=context_needs)
        session_memory_task=self.context_loader.load_session_context(business_id=request.business_id,
                                                                     session_id=request.session_id,
                                                                     user_id=request.user_id, data_type=data_type)

        results=await asyncio.gather(business_resources_task, session_memory_task, return_exceptions=True)

        business_resources=results[0]
        session_result=results[1]

        # Handle business_resources failure
        if isinstance(business_resources, Exception):
            logger.error(f"Failed to load business resources: {business_resources}",
                         extra={"business_id": request.business_id, "error": str(business_resources)})
            from context_engine.memory.context_loading.models import ParallelLoadResult
            business_resources=ParallelLoadResult(errors=[str(business_resources)])

        # Handle session memory failure
        if isinstance(session_result, Exception):
            logger.error(f"Failed to load session memory: {session_result}",
                         extra={"business_id": request.business_id, "session_id": request.session_id})
            langchain_memory=await self._create_fallback_memory(request)
            session_context=None
            tracker.add_warning(WARN_SESSION_MEMORY_DEGRADED,
                f"Session memory load failed, using fallback: {session_result}",
                "context_loading", "degraded")
        else:
            langchain_memory, session_context=session_result

        # Emit warnings for any parallel load errors (KB failures, summary failures)
        if hasattr(business_resources, 'errors') and business_resources.errors:
            for err in business_resources.errors:
                if "kb" in str(err).lower():
                    tracker.add_warning(WARN_KB_LOAD_FAILED, str(err), "context_loading", "warning")

        tracker.end_stage("context_loading", metadata={"has_prior_context": session_context is not None,
                                                       "summary_length": len(
                                                           langchain_memory.moving_summary_buffer) if langchain_memory.moving_summary_buffer else 0,
                                                       "history_message_count": len(
                                                           langchain_memory.chat_memory.messages),
                                                       "load_errors": business_resources.errors if hasattr(
                                                           business_resources, 'errors') else [],
                                                       "load_times": business_resources.load_times if hasattr(
                                                           business_resources, 'load_times') else {},
                                                       "context_needs": context_needs.model_dump() if hasattr(
                                                           context_needs, "model_dump") else None})

        return langchain_memory, session_context, business_resources

    def _resolve_active_focus(self, request: Request, langchain_memory: Any, tracker: Any) -> Any:
        """Resolve working-memory focus from already-loaded request/session context."""
        if not self.active_focus_resolver:
            return None

        tracker.start_stage("active_focus_resolution")
        try:
            recent_messages=list(getattr(getattr(langchain_memory, "chat_memory", None), "messages", []) or [])
            conversation_summary=getattr(langchain_memory, "moving_summary_buffer", "") or ""
            active_focus=self.active_focus_resolver.resolve(
                request=request,
                conversation_summary=conversation_summary,
                recent_messages=recent_messages,
            )
            tracker.end_stage(
                "active_focus_resolution",
                metadata=active_focus.model_dump() if active_focus else {"resolved": False},
            )
            return active_focus
        except Exception as e:
            logger.warning(f"Active focus resolution failed, continuing without focus: {e}")
            tracker.end_stage("active_focus_resolution", metadata={"error": str(e)})
            return None

    @staticmethod
    def _count_kb_entries(kb_context: Any) -> int:
        """Count resolved KB entries without exposing their content."""
        if not kb_context:
            return 0
        if getattr(kb_context, "trace", None):
            return len(kb_context.trace or [])
        total=0
        for field in ("policies", "style_guides", "checklists", "terminologies", "templates", "exemplars"):
            total+=len(getattr(kb_context, field, None) or [])
        return total

    async def _create_fallback_memory(self, request: Request) -> Any:
        """Create fallback memory when session loading fails."""
        from langchain_classic.memory import ConversationSummaryBufferMemory
        from langchain_core.chat_history import InMemoryChatMessageHistory
        from context_engine.memory.session_memory.langchain_history_adapter import LCMessageHistoryAdapter

        if not request.session_id:
            return ConversationSummaryBufferMemory(
                llm=self.context_loader.language_model,
                chat_memory=InMemoryChatMessageHistory(),
                return_messages=True,
                max_token_limit=1600,
            )

        history_adapter=LCMessageHistoryAdapter(store=self.context_loader.store, business_id=request.business_id,
                                                session_id=request.session_id, user_id=request.user_id)
        return ConversationSummaryBufferMemory(llm=self.context_loader.language_model, chat_memory=history_adapter,
                                               return_messages=True, max_token_limit=1600)

    async def _refine_context_plan(self, request: Request, context_needs: Any, langchain_memory: Any,
                                   active_focus: Any, tracker: Any) -> Any:
        """
        Optionally refine ContextPlan after session memory is available.

        This replaces the old standalone query-rewrite step. Deterministic
        pre-load signals remain authoritative for context loading; refinement only
        shapes downstream query interpretation, layout hints, and trace metadata.
        """
        if not self.context_plan_refiner or not context_needs:
            return context_needs
        if not getattr(context_needs, "should_refine_with_llm", False):
            return context_needs

        tracker.start_stage("context_plan_refinement")
        try:
            refined_plan=await self.context_plan_refiner.refine(
                request=request,
                plan=context_needs,
                conversation_summary=langchain_memory.moving_summary_buffer or "",
                recent_messages=langchain_memory.chat_memory.messages or [],
                document_filenames=trusted_document_filenames(request),
                active_focus=active_focus,
            )
            tracker.end_stage("context_plan_refinement", metadata={
                "applied": getattr(refined_plan, "refinement_applied", False),
                "confidence": getattr(refined_plan, "refinement_confidence", None),
                "intent": getattr(refined_plan, "refinement_intent", None),
                "rejected_reason": getattr(refined_plan, "refinement_rejected_reason", None),
                "focus_source": getattr(active_focus, "source", None) if active_focus else None,
            })
            return refined_plan

        except Exception as e:
            logger.warning(f"Context plan refinement failed, continuing with deterministic plan: {e}")
            tracker.end_stage("context_plan_refinement", metadata={"error": str(e)})
            from context_engine.models.execution_warning import WARN_QUERY_REWRITE_FAILED
            tracker.add_warning(WARN_QUERY_REWRITE_FAILED,
                f"Context plan refinement failed, using deterministic plan: {e}",
                "context_plan_refinement")
            return context_needs

    async def _execute_tools(self, mcp_context: Any, tracker: Any) -> Any:
        """Execute MCP tools based on user query."""
        tracker.start_stage("tool_execution")

        tool_result=await self.tool_executor.run_tools_async(mcp_context)

        # Forward tool-stage warnings to the request tracker
        for w in getattr(tool_result, "execution_warnings", []):
            tracker.add_warning(w.get("code", "TOOL_WARNING"), w.get("message", ""),
                                w.get("stage", "tool_execution"), w.get("severity", "warning"))

        tracker.end_stage("tool_execution",
                          metadata={"tool_calls_count": len(tool_result.tool_calls) if tool_result.tool_calls else 0,
                                    "has_selection_message": tool_result.selection_message is not None,
                                    "tool_result_count": len(
                                        tool_result.tool_result_messages) if tool_result.tool_result_messages else 0})

        return tool_result

    async def _build_prompt(self, mcp_context: Any, langchain_memory: Any, tool_result: Any, tracker: Any) -> Any:
        """Build final prompt messages for LLM."""
        tracker.start_stage("prompt_building")

        final_messages=await self.prompt_builder.synthesize(mcp_context,
                                                            chat_history=langchain_memory.chat_memory.messages,
                                                            selection_message=tool_result.selection_message,
                                                            tool_result_messages=tool_result.tool_result_messages,
                                                            summary_memory=langchain_memory.moving_summary_buffer,
                                                            tool_metadata_by_name=getattr(tool_result, "tool_metadata_by_name", None))

        # Forward optimization warnings from SmartContextManager to the tracker
        # Warnings are stored on the per-request MCPContext (not the singleton PromptBuilder)
        for w in getattr(mcp_context, "_optimization_warnings", []):
            tracker.add_warning(w.get("code", "CONTEXT_WARNING"), w.get("message", ""),
                                w.get("stage", "context_optimization"), w.get("severity", "info"))

        tracker.end_stage("prompt_building", metadata={"message_count": len(final_messages) if final_messages else 0})

        return final_messages
