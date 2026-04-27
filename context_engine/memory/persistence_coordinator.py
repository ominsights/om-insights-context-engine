# context_engine/memory/persistence_coordinator.py
"""
Persistence Coordinator for handling all post-turn data persistence.

This module provides the PersistenceCoordinator class that orchestrates
all WRITE operations after request processing completes.

ENHANCEMENT:
- Added query cache population after full pipeline responses
- Cache is populated asynchronously (fire-and-forget)
- Enables Tier 1 cache hits for future similar queries
"""

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Optional, Dict, Any, List, Literal

from langchain_classic.memory import ConversationSummaryBufferMemory
from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage

from context_engine.core.interfaces import PersistenceCoordinatorProtocol, MemoryCompressionProtocol
from context_engine.memory.business_memory.business_memory_store import BusinessSummaryStore
from context_engine.memory.compression_strategy import DefaultCompressionStrategy
from context_engine.memory.session_memory.session_memory_store import SessionMemoryStore
from context_engine.models.mcp_context import MCPContext
from context_engine.models.session import SessionContext, ChatMessage as CEChatMessage
from shared_layer.logging import StructuredLogger, log_operation

logger=StructuredLogger.get_logger("context-engine")


class PersistenceCoordinator(PersistenceCoordinatorProtocol):
	"""
	Coordinates all persistence operations after turn completion.
	
	This coordinator focuses exclusively on WRITE operations:
	- Persisting session memory updates (Redis/in-memory)
	- Persisting rolling summary updates (session metadata)
	- Persisting business summary updates (MongoDB)
	- Future: Analytics, audit logs, user preferences, etc.
	
	The coordinator does NOT perform any read operations. All context loading
	is handled by the ContextLoader before request processing.
	
	This separation enables:
	- Clear separation of concerns (read vs write)
	- Parallel execution of independent persistence operations
	- Easy testing (mock writes without worrying about reads)
	- Future extensibility (add more persistence targets without touching loading)
	
	Key features:
		- Dedicated background execution lane for persistence work
	- Intelligent memory compression when token budget is exceeded (via CompressionStrategy)
	- Deterministic rollup of conversation history at fixed intervals
	- Cross-turn persistence using external store (not LangChain's in-process memory)
	"""
	
	def __init__(self, session_memory_store: SessionMemoryStore, summary_store: BusinessSummaryStore,
					 language_model: BaseLanguageModel, *, max_token_limit: int = 1600, rollup_every_n_turns: int = 10,
					 keep_last_messages: int = 4, compression_enabled: bool = True, compression_threshold: float = 0.8,
					 compression_target: float = 0.6, compression_keep_recent: int = 3, max_summary_tokens: int = 1600,
					 compression_strategy: Optional[MemoryCompressionProtocol] = None,
					 summary_update_every_n_turns: int = 1, mongo_persist_every_n_turns: int = 3,
					 mongo_keep_messages: int = 16, track_kb_in_summary: bool = True,
					 session_timeout_seconds: int = 20, business_summary_timeout_seconds: int = 5,
					 mongo_retry_attempts: int = 2, mongo_retry_backoff_seconds: float = 1.0,
					 max_workers: int = 8, ) -> None:
		"""
		Initialize the Persistence Coordinator with storage and configuration.
		
		Args:
			session_memory_store: Store for persisting session memory (Redis/in-memory)
			summary_store: Store for persisting business summaries (MongoDB)
			language_model: LLM for generating conversation summaries
			max_token_limit: Maximum tokens for LangChain's buffer memory (default: 1600)
			rollup_every_n_turns: Number of turns before triggering history rollup (default: 10)
			keep_last_messages: Number of recent messages to keep after rollup (default: 4)
			compression_enabled: Enable intelligent memory compression (default: True)
			compression_threshold: Token budget threshold to trigger compression (default: 0.8 = 80%)
			compression_target: Target compression ratio (default: 0.6 = 40% reduction)
			compression_keep_recent: Number of recent messages to keep in full during compression (default: 3)
			max_summary_tokens: Hard cap on rolling summary token count (default: 1600)
			compression_strategy: Optional injectable compression strategy (uses default if None)
		"""
		self.session_memory_store=session_memory_store
		self.summary_store=summary_store
		self.language_model=language_model
		self.max_token_limit=max_token_limit
		self.rollup_every_n_turns=rollup_every_n_turns
		self.keep_last_messages=keep_last_messages
		self.compression_enabled=compression_enabled
		self.compression_threshold=compression_threshold
		self.compression_keep_recent=compression_keep_recent
		self.summary_update_every_n_turns=summary_update_every_n_turns
		self.mongo_persist_every_n_turns=mongo_persist_every_n_turns
		self.mongo_keep_messages=mongo_keep_messages
		self.track_kb_in_summary=track_kb_in_summary
		self.session_timeout_seconds=session_timeout_seconds
		self.business_summary_timeout_seconds=business_summary_timeout_seconds
		self.mongo_retry_attempts=max(1, mongo_retry_attempts)
		self.mongo_retry_backoff_seconds=max(0.0, mongo_retry_backoff_seconds)
		self._executor=ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="ce-persist")
		
		# Use injected compression strategy or create default
		if compression_strategy:
			self.compression_strategy=compression_strategy
		elif compression_enabled:
			self.compression_strategy=DefaultCompressionStrategy(language_model=language_model,
																 max_token_limit=max_token_limit,
																 compression_threshold=compression_threshold,
																 compression_target=compression_target,
																 compression_keep_recent=compression_keep_recent,
																 rollup_every_n_turns=rollup_every_n_turns,
																 keep_last_messages=keep_last_messages,
																 max_summary_tokens=max_summary_tokens, )
		else:
			self.compression_strategy=None
	
	@log_operation(component="PersistenceCoordinator")
	async def persist_turn_async(self, *, business_id: str, session_id: str, user_id: Optional[str] = None,
								 user_query: str, ai_response: str, langchain_memory: ConversationSummaryBufferMemory,
								 mcp_context: MCPContext, session_context: Optional[SessionContext] = None,
								 mode: Literal["full", "essential"] = "full", ) -> Dict[
			str, Any]:
		"""
		Persist all post-turn data sequentially for proper dependency handling.
		
		This method orchestrates two persistence operations in sequence:
		1. Session memory persistence (Redis/in-memory) - includes compression and rollup
		2. Business summary persistence (MongoDB) - long-term user intent insights
		
		Sequential execution is required because business summary generation depends on
		the turn_count from session persistence to determine when to generate summaries.
		
		The session memory persistence includes:
		- Saving the user/AI exchange to memory
		- Intelligent compression if token budget is exceeded
		- Deterministic rollup every N turns
		- Updating rolling summaries and metadata
		
		The business summary persistence includes:
		- Generating user intent summaries every 5 turns (configurable)
		- Storing per-session summaries in MongoDB
		- Capturing what users are looking for to help business owners make decisions
		
		Args:
			business_id: Unique identifier for the business/tenant
			session_id: Unique identifier for the conversation session
			user_query: User's message in this turn
			ai_response: AI's response in this turn
			langchain_memory: LangChain memory instance for the session
			mcp_context: MCP context containing request and tool results
			session_context: Optional existing session context
			
		Returns:
			Dictionary containing persistence metrics:
				- session_persisted: Whether session memory was persisted successfully
				- summaries_updated: Whether business summaries were updated successfully
				- compression_applied: Whether compression was triggered
				- rollup_applied: Whether rollup was triggered
				- summary_generated: Whether business summary was generated this turn
				- timings: Sub-timers for each persistence operation (ms)
				
		Raises:
			Exception: If either persistence operation fails, the exception is propagated
		"""
		import time
		
		try:
			# Track overall persistence timing
			persist_start=time.time()
			
			session_result=await self._run_blocking(
				self._persist_session_memory,
				langchain_memory,
				business_id,
				session_id,
				user_id,
				user_query,
				ai_response,
				session_context,
				self._extract_turn_metadata(mcp_context),
				mode,
				timeout=self.session_timeout_seconds,
			)
			
			# Get actual_turn_for_mongo (never resets) for business summary tracking
			# This is the true cumulative turn count, not affected by rollup resets
			actual_turn_for_mongo=session_result.get("actual_turn_for_mongo", session_result.get("total_turns", 0))
			rolling_summary=session_result.get("rolling_summary", "")
			conversation_history=langchain_memory.chat_memory.messages
			summary_result={"timings": {"mongo_write_ms": 0.0}, "summary_persisted": False}
			persistence_errors=[]
			skipped_steps=[]
			if mode=="full":
				try:
					summary_result=await self._run_blocking(
						self._persist_business_summaries,
						mcp_context,
						actual_turn_for_mongo,
						conversation_history,
						rolling_summary,
						timeout=self.business_summary_timeout_seconds,
					)
				except Exception as exc:
					logger.warning(
						f"Business summary persistence failed for session {session_id}: {exc}",
						business_id=business_id,
						session_id=session_id,
						error_type=type(exc).__name__,
						persistence_stage="business_summary",
					)
					persistence_errors.append("business_summary_persist_failed")
			else:
				skipped_steps.append("business_summary_checkpoint")
			
			persist_total_ms=(time.time() - persist_start) * 1000
			
			# Combine timing metrics from both operations
			timings={"persist_total_ms": persist_total_ms, **session_result.get("timings", {}),
					 **summary_result.get("timings", {})}
			
			logger.info(f"Turn persistence completed successfully for session {session_id}",
						extra={"business_id": business_id, "session_id": session_id, "session_result": session_result,
							   "summary_persisted": summary_result.get("summary_persisted", False), "timings": timings})
			
			return {"session_persisted": True, "summaries_updated": summary_result.get("summary_persisted", False),
					"summary_persisted": summary_result.get("summary_persisted", False), "timings": timings,
					"mode": mode, "skipped_steps": skipped_steps, "errors": persistence_errors,
					**{k: v for k, v in session_result.items() if k not in ("timings", "rolling_summary")}}
		
		except Exception as e:
			logger.error(f"Failed to persist turn for session {session_id}: {str(e)}",
						 extra={"business_id": business_id, "session_id": session_id, "error_type": type(e).__name__},
						 exc_info=True)
			raise
	
	def _persist_session_memory(self, memory: ConversationSummaryBufferMemory, business_id: str, session_id: str,
								user_id: Optional[str], user_text: str, ai_text: str,
								context: Optional[SessionContext] = None, turn_meta: Optional[Dict[str, Any]] = None,
								mode: Literal["full", "essential"] = "full") -> Dict[str, Any]:
		"""
		Persist session memory with unified compression/rollup logic.
		
		OPTIMIZED FLOW (max 1 LLM call per turn):
		┌─────────────────────────────────────────────────────────────────────┐
		│ 1. Save user/AI exchange directly to session storage                │
		│ 2. Reload fresh context to avoid stale data                         │
		│ 3. Check triggers via CompressionStrategy:                          │
		│    ├─ Token budget > 80% → Unified Compress+Rollup (LLM call)       │
		│    ├─ Turn count >= 10   → Unified Compress+Rollup (LLM call)       │
		│    └─ Turn count % 5 == 0 AND no compress → Rolling Summary (LLM)   │
		│ 4. Update metadata and trim history if needed                       │
		└─────────────────────────────────────────────────────────────────────┘
		
		Args:
			memory: LangChain memory instance for the session
			business_id: Unique identifier for the business/tenant
			session_id: Unique identifier for the conversation session
			user_text: User's message in this turn
			ai_text: AI's response in this turn
			context: Optional existing session context (unused, kept for compatibility)
			
		Returns:
			Dictionary containing persistence metrics and rolling_summary for reuse
		"""
		timings={}
		
		# Step 1: Persist the new turn directly to the session store so per-message
		# metadata survives end-to-end.
		redis_write_start=time.time()
		new_messages=[
			CEChatMessage(role="human", content=user_text, meta={}),
			CEChatMessage(role="ai", content=ai_text, meta=turn_meta or {}),
		]
		self.session_memory_store.append_messages(business_id, session_id, new_messages, user_id)
		timings["redis_initial_write_ms"]=(time.time() - redis_write_start) * 1000
		
		# Step 2: Reload fresh context
		reload_start=time.time()
		latest_context=self.session_memory_store.load_context(business_id, session_id, user_id) or SessionContext(
			business_id=business_id, session_id=session_id, user_id=user_id, history=[], meta={})
		latest_context.meta=dict(latest_context.meta or {})
		timings["redis_reload_ms"]=(time.time() - reload_start) * 1000
		
		# Convert to LangChain messages
		langchain_messages: List[BaseMessage]=[self._to_langchain_message(msg) for msg in
											   (latest_context.history or [])]
		
		# Calculate turn counts
		turn_count=int(latest_context.meta.get("turn_count", 0)) + 1
		total_turns=int(latest_context.meta.get("total_turns", 0)) + 1
		prior_summary=latest_context.meta.get("rolling_summary", "") or ""
		
		compression_applied=False
		rollup_applied=False
		summary_updated=False
		updated_summary=prior_summary

		# Pre-commit turn counters before any expensive summary generation.
		# This keeps follow-up turns, Mongo checkpoint cadence, and cache-heavy
		# rapid-fire sessions truthful even when rolling-summary generation is
		# slower than ideal.
		precommit_start=time.time()
		self.session_memory_store.update_meta(
			business_id,
			session_id,
			{
				"turn_count": turn_count,
				"total_turns": total_turns,
			},
			user_id,
		)
		timings["redis_meta_precommit_ms"]=(time.time() - precommit_start) * 1000
		
		# Step 3: Summary/compression is optional maintenance work. Under degraded
		# mode we still commit the turn but skip expensive summarization so the
		# background lane cannot pile up under load.
		if mode=="essential":
			timings["summary_generation_ms"]=0.0
		elif self.compression_strategy and langchain_messages:
			should_compress, reason=self.compression_strategy.should_compress(langchain_messages, turn_count)
			
			if should_compress:
				# Use compression strategy for unified compress+rollup
				compress_start=time.time()
				keep_count=min(self.compression_keep_recent, self.keep_last_messages)
				
				result=self.compression_strategy.compress_and_rollup(messages=langchain_messages,
																	 prior_summary=prior_summary,
																	 keep_recent=keep_count,
																	 max_token_limit=self.max_token_limit, )
				
				updated_summary=result["summary"]
				compression_applied=result["compression_applied"]
				rollup_applied=result["rollup_applied"]
				summary_updated=result["summary_updated"]
				timings.update(result.get("timings", {}))
				
				# Save compressed history
				if result["retained_messages"]:
					retained_ce_messages=[self._to_context_engine_message(msg) for msg in result["retained_messages"]]
					latest_context.history=retained_ce_messages
					self.session_memory_store.save_context(latest_context)
				
				# Reset turn count if rollup was triggered
				if reason=="turn_threshold_reached":
					turn_count=0
			
			elif turn_count % self.summary_update_every_n_turns==0 and turn_count >= 2:
				# Rolling summary update (no full compression needed)
				summary_gen_start=time.time()
				# When prior_summary is empty (first generation), summarize ALL session
				# messages so the summary covers the full session, not just the last turn.
				if not prior_summary and langchain_messages:
					updated_summary=self.compression_strategy.generate_rolling_summary(
						user_text, ai_text, prior_summary, full_history=langchain_messages)
				else:
					updated_summary=self.compression_strategy.generate_rolling_summary(user_text, ai_text, prior_summary)
				summary_updated=True
				timings["summary_generation_ms"]=(time.time() - summary_gen_start) * 1000
		
		elif turn_count % self.summary_update_every_n_turns==0 and turn_count >= 2 and not self.compression_strategy:
			# Fallback: rolling summary without compression strategy
			summary_gen_start=time.time()
			delta_messages: List[BaseMessage]=[]
			if user_text:
				delta_messages.append(HumanMessage(content=user_text))
			if ai_text:
				delta_messages.append(AIMessage(content=ai_text))
			
			if delta_messages:
				temporary_memory=ConversationSummaryBufferMemory(llm=self.language_model, return_messages=True)
				updated_summary=temporary_memory.predict_new_summary(delta_messages, prior_summary)
				summary_updated=True
			
			timings["summary_generation_ms"]=(time.time() - summary_gen_start) * 1000
		
		# Step 4: Update metadata with the latest summary state. Counter fields are
		# written again here so rollup-triggered resets remain authoritative.
		meta_update_start=time.time()
		meta_patch={
			"turn_count": turn_count,
			"total_turns": total_turns,
			"rolling_summary": str(updated_summary),
			"rolling_summary_turn": total_turns,
		}
		self.session_memory_store.update_meta(business_id, session_id, meta_patch, user_id)
		timings["redis_meta_update_ms"]=(time.time() - meta_update_start) * 1000
		
		# Trim history if rollup was applied
		if rollup_applied:
			trim_start=time.time()
			self.session_memory_store.trim_history_keep_last(business_id, session_id, self.keep_last_messages, user_id)
			timings["redis_trim_history_ms"]=(time.time() - trim_start) * 1000
		
		return {"compression_applied": compression_applied, "rollup_applied": rollup_applied,
				"summary_updated": summary_updated, "turn_count": turn_count, "total_turns": total_turns,
				"actual_turn_for_mongo": total_turns, "rolling_summary": updated_summary, "timings": timings,
				"degraded_mode": mode=="essential"}
	
	def _persist_business_summaries(self, mcp_context: MCPContext, total_turns: int,
									conversation_history: List[BaseMessage], rolling_summary: str = "") -> Dict[
		str, Any]:
		"""
		Persist business summaries to long-term storage (MongoDB).
		
		OPTIMIZED: Reuses rolling_summary from session persistence instead of
		making a separate LLM call. The rolling summary already captures user
		intent and conversation context - no need to generate it twice.
		
		If business owners need a different "intent" view in the future,
		that can be a read-time transformation or a separate batch job.
		
		Args:
			mcp_context: MCP context containing request, response, and metadata
			total_turns: Total cumulative turn count for the session (never resets)
			conversation_history: Full conversation history (for fallback only)
			rolling_summary: Pre-computed rolling summary from session persistence
			
		Returns:
			Dictionary containing timing metrics:
				- timings: Sub-timers for MongoDB operations (ms)
				- summary_persisted: Whether summary was written to MongoDB
		"""
		import time
		
		timings={}
		summary_persisted=False
		
		# Once a session reaches the checkpoint threshold, keep Mongo current on
		# subsequent turns. This preserves high-fidelity restoration and truthful
		# long-term summaries for active sessions instead of letting Mongo lag
		# behind by multiple turns.
		should_persist=(total_turns >= self.mongo_persist_every_n_turns)
		
		if should_persist:
			mongo_start=time.time()
			
			# Reuse rolling_summary - NO separate LLM call needed
			# The rolling summary already captures conversation context and user intent
			summary_to_store=rolling_summary if rolling_summary else "No summary available yet"
			
			# Save last N raw messages for session restoration
			# When Redis TTL expires and user returns, these messages provide
			# specific recall instead of just vague summary context
			recent_messages_for_restore=[]
			if conversation_history:
				keep_count=min(self.mongo_keep_messages, len(conversation_history))
				for msg in conversation_history[-keep_count:]:
					role="human" if isinstance(msg, HumanMessage) else "ai"
					content=getattr(msg, "content", "") or ""
					recent_messages_for_restore.append({"role": role, "content": content})
			
			# Build a lightweight proxy so we never mutate the caller's mcp_context.
			# Steering rule: fire-and-forget tasks must not close over response
			# dictionaries that the main path may still reference.
			summary_payload={"session_summary": summary_to_store, "session_id": mcp_context.session_id,
							 "turn_count": total_turns,
							 "recent_messages": recent_messages_for_restore}
			
			from types import SimpleNamespace
			summary_proxy=SimpleNamespace(
				request=mcp_context.request,
				session_id=mcp_context.session_id,
				response=summary_payload,
			)
			
			last_error=None
			for attempt in range(1, self.mongo_retry_attempts + 1):
				if self.summary_store.update_summaries(summary_proxy):
					timings["mongo_write_ms"]=(time.time() - mongo_start) * 1000
					summary_persisted=True
					break
				last_error="upsert_returned_false"
				if attempt < self.mongo_retry_attempts:
					time.sleep(self.mongo_retry_backoff_seconds)
			if not summary_persisted:
				timings["mongo_write_ms"]=(time.time() - mongo_start) * 1000
				raise RuntimeError(f"Mongo summary checkpoint failed after {self.mongo_retry_attempts} attempts: {last_error}")
		else:
			timings["mongo_write_ms"]=0.0
		
		return {"timings": timings, "summary_persisted": summary_persisted}
	
	@staticmethod
	def _extract_turn_metadata(mcp_context: MCPContext) -> Dict[str, Any]:
		"""
		Extract structured metadata from the current turn's MCP context.
		
		This metadata enriches the AI message in session history, making
		rolling summaries more informative. Vertical-agnostic — works for
		any professional domain.
		"""
		meta={}
		
		# Tools that were executed this turn
		active_tools=getattr(mcp_context.request, "active_tools", None)
		if active_tools:
			meta["tools_used"]=active_tools
		
		# Documents referenced (from request filters or filenames)
		filters=getattr(mcp_context.request, "filters", None) or {}
		doc_id=filters.get("document_id")
		if doc_id:
			meta["document_id"]=doc_id
		
		doc_filenames=getattr(mcp_context.request, "document_filenames", None)
		if doc_filenames:
			meta["documents_referenced"]=doc_filenames[:5]
		
		# Domain context
		domain=getattr(mcp_context.request, "domain", None)
		if domain and domain!="all":
			meta["domain"]=domain
		
		# KB entries applied this turn (for summary enrichment)
		kb_context=getattr(mcp_context, "kb_context", None)
		if kb_context and hasattr(kb_context, "trace") and kb_context.trace:
			kb_titles=[t.title for t in kb_context.trace if t.title]
			if kb_titles:
				meta["kb_entries_applied"]=kb_titles[:5]
		
		return meta
	
	@staticmethod
	def _to_langchain_message(message: CEChatMessage) -> BaseMessage:
		"""
		Convert Context Engine message to LangChain message format.
		
		Args:
			message: Context Engine ChatMessage instance
			
		Returns:
			BaseMessage: Corresponding LangChain message (HumanMessage, AIMessage, or SystemMessage)
		"""
		role=(message.role or "").lower()
		additional_kwargs={"ce_meta": dict(message.meta or {})} if (message.meta or {}) else {}
		if role in ("human", "user"):
			return HumanMessage(content=message.content or "", additional_kwargs=additional_kwargs)
		if role in ("ai", "assistant"):
			return AIMessage(content=message.content or "", additional_kwargs=additional_kwargs)
		if role=="system":
			return SystemMessage(content=message.content or "", additional_kwargs=additional_kwargs)
		return AIMessage(content=message.content or "", additional_kwargs=additional_kwargs)
	
	@staticmethod
	def _to_context_engine_message(message: BaseMessage) -> CEChatMessage:
		"""
		Convert LangChain message to Context Engine message format.
		
		Args:
			message: LangChain BaseMessage instance
			
		Returns:
			CEChatMessage: Corresponding Context Engine message with role and content
		"""
		if isinstance(message, HumanMessage):
			return CEChatMessage(role="human", content=message.content or "",
								meta=dict(getattr(message, "additional_kwargs", {}) or {}).get("ce_meta") or {})
		if isinstance(message, AIMessage):
			return CEChatMessage(role="ai", content=message.content or "",
								meta=dict(getattr(message, "additional_kwargs", {}) or {}).get("ce_meta") or {})
		if isinstance(message, SystemMessage):
			return CEChatMessage(role="system", content=message.content or "",
								meta=dict(getattr(message, "additional_kwargs", {}) or {}).get("ce_meta") or {})
		return CEChatMessage(role="ai", content=getattr(message, "content", "") or "",
							meta=dict(getattr(message, "additional_kwargs", {}) or {}).get("ce_meta") or {})

	async def _run_blocking(self, func, *args, timeout: int):
		"""Run blocking persistence work in the dedicated executor with bounded time."""
		loop=asyncio.get_running_loop()
		bound=partial(func, *args)
		return await asyncio.wait_for(loop.run_in_executor(self._executor, bound), timeout=timeout)
