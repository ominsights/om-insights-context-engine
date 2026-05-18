# context_engine/memory/persistence/persistence_coordinator.py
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
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Optional, Dict, Any, Literal

from langchain_classic.memory import ConversationSummaryBufferMemory
from langchain_core.language_models import BaseLanguageModel

from context_engine.memory.compression.protocols import MemoryCompressionProtocol
from context_engine.memory.persistence.business_summary_checkpoint import BusinessSummaryCheckpointWriter
from context_engine.memory.persistence.protocols import PersistenceCoordinatorProtocol
from context_engine.memory.persistence.session_writer import SessionMemoryWriter
from context_engine.memory.persistence.turn_metadata import extract_turn_metadata
from context_engine.memory.business_memory.business_memory_store import BusinessSummaryStore
from context_engine.memory.session_memory.base_store import BaseSessionMemoryStore
from context_engine.models.mcp_context import MCPContext
from context_engine.models.session import SessionContext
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

	def __init__(self, session_memory_store: BaseSessionMemoryStore, summary_store: BusinessSummaryStore,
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
			compression_strategy: Optional injectable compression strategy. DI owns construction.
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

		self.compression_strategy=compression_strategy if compression_enabled else None
		self._session_writer=SessionMemoryWriter(
			session_memory_store,
			language_model,
			max_token_limit=max_token_limit,
			rollup_every_n_turns=rollup_every_n_turns,
			keep_last_messages=keep_last_messages,
			compression_keep_recent=compression_keep_recent,
			summary_update_every_n_turns=summary_update_every_n_turns,
			compression_strategy=self.compression_strategy,
		)
		self._summary_checkpoint_writer=BusinessSummaryCheckpointWriter(
			summary_store,
			mongo_persist_every_n_turns=mongo_persist_every_n_turns,
			mongo_keep_messages=mongo_keep_messages,
			mongo_retry_attempts=mongo_retry_attempts,
			mongo_retry_backoff_seconds=mongo_retry_backoff_seconds,
		)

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
				self._session_writer.persist,
				langchain_memory,
				business_id,
				session_id,
				user_id,
				user_query,
				ai_response,
				session_context,
				extract_turn_metadata(mcp_context),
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
						self._summary_checkpoint_writer.persist,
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

	async def _run_blocking(self, func, *args, timeout: int):
		"""Run blocking persistence work in the dedicated executor with bounded time."""
		loop=asyncio.get_running_loop()
		bound=partial(func, *args)
		return await asyncio.wait_for(loop.run_in_executor(self._executor, bound), timeout=timeout)
