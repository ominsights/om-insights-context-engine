# context_engine/phases/pre_llm/default_pre_llm_phase.py
"""
Default Pre-LLM Phase Implementation.

Orchestrates the pre-LLM processing pipeline with injectable sub-components:
1. Context Loading (ContextLoaderProtocol, ParallelLoaderProtocol)
1.5. Query Rewriting (QueryRewriterProtocol) — expands vague queries
2. MCP Context Assembly (MCPContextAssemblerProtocol)
3. Tool Execution (ToolExecutorProtocol)
4. Prompt Building (PromptBuilderProtocol)
"""

import asyncio
from typing import Any, Optional, Tuple

from context_engine.core.interfaces import (ContextLoaderProtocol, ParallelLoaderProtocol, ToolExecutorProtocol,
											PromptBuilderProtocol, QueryRewriterProtocol,
											ContextNeedsDetectorProtocol, )
from context_engine.core.phases import PreLLMPhaseProtocol, MCPContextAssemblerProtocol
from context_engine.models.execution_warning import WARN_SESSION_MEMORY_DEGRADED, WARN_KB_LOAD_FAILED
from context_engine.models.phase_results import PreLLMResult
from context_engine.models.context_strategy import ContextStrategyTrace
from context_engine.models.request import Request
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
				 query_rewriter: Optional[QueryRewriterProtocol] = None,
				 context_needs_detector: Optional[ContextNeedsDetectorProtocol] = None, ):
		"""
		Initialize pre-LLM phase with injectable components.
		
		Args:
			context_loader: Loads session context from Redis
			parallel_loader: Loads business resources in parallel
			mcp_assembler: Assembles MCPContext from components
			tool_executor: Executes MCP tools
			prompt_builder: Builds final prompt messages
			query_rewriter: Optional query rewriter for expanding vague queries
			context_needs_detector: Optional detector for pre-load context decisions
		"""
		self.context_loader=context_loader
		self.parallel_loader=parallel_loader
		self.mcp_assembler=mcp_assembler
		self.tool_executor=tool_executor
		self.prompt_builder=prompt_builder
		self.query_rewriter=query_rewriter
		self.context_needs_detector=context_needs_detector
	
	async def execute(self, request: Request, tracker: Any) -> PreLLMResult:
		"""
		Execute pre-LLM phase.
		
		Pipeline:
		1. Load context (session + business) in parallel
		1.5. Rewrite query using conversation context (if rewriter available)
		2. Assemble MCP context
		3. Execute MCP tools (using rewritten query)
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

		# Step 1.5: Query Rewrite (uses conversation context to expand vague queries)
		# Skip rewrite when user explicitly selected tools — the rewrite is primarily
		# for improving tool selection, which is already bypassed with active_tools.
		# This saves ~3s of LLM latency on the critical path.
		rewrite_result = None
		has_explicit_tools = bool(getattr(request, 'active_tools', None))
		if not has_explicit_tools:
			rewrite_result = await self._rewrite_query(request, langchain_memory, tracker)
			if rewrite_result and rewrite_result.was_rewritten:
				effective = rewrite_result.effective_query
				# Guard: only replace if the rewritten query is valid (min 3 chars, matching Request.query constraint)
				if len(effective.strip()) >= 3:
					request = request.model_copy(update={"query": effective})
		
		# Step 2: Assemble MCP Context
		mcp_context=self.mcp_assembler.assemble(request, langchain_memory, business_resources, tracker)
		mcp_context.context_strategy=ContextStrategyTrace.from_plan(context_needs)
		mcp_context.context_strategy.mark_actual(
			cross_session_loaded=bool(mcp_context.memory.get("previous_session_context")),
			kb_entries_loaded=self._count_kb_entries(getattr(mcp_context, "kb_context", None)),
		)
		
		# Attach rewrite metadata to MCPContext for observability and prompt enrichment
		if rewrite_result and rewrite_result.was_rewritten:
			mcp_context.memory["query_rewrite"] = (
				f"Original query: {rewrite_result.original}\n"
				f"Intent: {rewrite_result.intent}"
			)
		
		# Step 3: Execute MCP Tools
		tool_result=await self._execute_tools(mcp_context, tracker)
		if getattr(mcp_context, "context_strategy", None):
			mcp_context.context_strategy.mark_actual(
				tool_calls_count=len(tool_result.tool_calls) if tool_result.tool_calls else 0,
				tool_result_count=len(tool_result.tool_result_messages) if tool_result.tool_result_messages else 0,
				tools_skipped=not bool(tool_result.tool_calls or tool_result.tool_result_messages),
			)
		
		# Step 4: Build Prompt
		final_messages=await self._build_prompt(mcp_context, langchain_memory, tool_result, tracker)
		
		debug_logs = tool_result.debug_logs if tool_result.debug_logs else []
		if context_needs and context_needs.reasons and request.debug:
			debug_logs.append(f"Context needs: {', '.join(context_needs.reasons)}")
		if rewrite_result and rewrite_result.was_rewritten:
			debug_logs.append(
				f"Query rewritten: '{rewrite_result.original}' → '{rewrite_result.rewritten}' "
				f"(intent={rewrite_result.intent}, confidence={rewrite_result.confidence:.2f})"
			)
		
		return PreLLMResult(final_messages=final_messages, mcp_context=mcp_context, langchain_memory=langchain_memory,
							session_context=session_context, debug_logs=debug_logs)
	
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
			from context_engine.models.context_loading import ParallelLoadResult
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
		from langchain.memory import ConversationSummaryBufferMemory
		from context_engine.memory.langchain_history_adapter import LCMessageHistoryAdapter
		
		history_adapter=LCMessageHistoryAdapter(store=self.context_loader.store, business_id=request.business_id,
												session_id=request.session_id, user_id=request.user_id)
		return ConversationSummaryBufferMemory(llm=self.context_loader.language_model, chat_memory=history_adapter,
											   return_messages=True, max_token_limit=1600)
	
	async def _rewrite_query(self, request: Request, langchain_memory: Any, tracker: Any) -> Any:
		"""
		Rewrite the user's query using conversation context.
		
		Runs only when a query_rewriter is configured and there's prior
		conversation context to draw from. First-turn queries pass through
		unchanged (the rewriter handles this internally).
		
		Returns None if rewriter is not configured.
		"""
		if not self.query_rewriter:
			return None
		
		tracker.start_stage("query_rewrite")
		
		try:
			# Extract context for the rewriter
			summary = langchain_memory.moving_summary_buffer or ""
			recent_messages = langchain_memory.chat_memory.messages or []
			document_filenames = getattr(request, "document_filenames", None) or []
			domain = getattr(request, "domain", "all") or "all"
			
			from context_engine.models.query_rewrite import RewrittenQuery
			result: RewrittenQuery = await self.query_rewriter.rewrite(
				query=request.query,
				conversation_summary=summary,
				recent_messages=recent_messages,
				document_filenames=document_filenames,
				domain=domain,
			)
			
			tracker.end_stage("query_rewrite", metadata={
				"was_rewritten": result.was_rewritten,
				"intent": result.intent,
				"confidence": result.confidence,
				"entity_count": len(result.key_entities),
			})
			
			return result
		
		except Exception as e:
			logger.warning(f"Query rewrite failed, continuing with original query: {e}")
			tracker.end_stage("query_rewrite", metadata={"error": str(e)})
			from context_engine.models.execution_warning import WARN_QUERY_REWRITE_FAILED
			tracker.add_warning(WARN_QUERY_REWRITE_FAILED,
				f"Query rewrite failed, using original: {e}", "query_rewrite")
			return None
	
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
															summary_memory=langchain_memory.moving_summary_buffer)
		
		# Forward optimization warnings from SmartContextManager to the tracker
		# Warnings are stored on the per-request MCPContext (not the singleton PromptBuilder)
		for w in getattr(mcp_context, "_optimization_warnings", []):
			tracker.add_warning(w.get("code", "CONTEXT_WARNING"), w.get("message", ""),
								w.get("stage", "context_optimization"), w.get("severity", "info"))
		
		tracker.end_stage("prompt_building", metadata={"message_count": len(final_messages) if final_messages else 0})
		
		return final_messages
