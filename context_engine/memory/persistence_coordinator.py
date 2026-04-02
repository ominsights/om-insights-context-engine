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
from typing import Optional, Dict, Any, List

from langchain.memory import ConversationSummaryBufferMemory
from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage

from context_engine.core.interfaces import PersistenceCoordinatorProtocol, MemoryCompressionProtocol
from context_engine.memory.business_memory.business_memory_store import BusinessSummaryStore
from context_engine.memory.compression_strategy import DefaultCompressionStrategy
from context_engine.memory.session_memory.session_memory_store import SessionMemoryStore
from context_engine.models.mcp_context import MCPContext
from context_engine.models.session import SessionContext, ChatMessage as CEChatMessage
from shared_layer.logging import StructuredLogger, log_operation

logger = StructuredLogger.get_logger("context-engine")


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
    - Parallel execution of session and business summary persistence
    - Intelligent memory compression when token budget is exceeded (via CompressionStrategy)
    - Deterministic rollup of conversation history at fixed intervals
    - Cross-turn persistence using external store (not LangChain's in-process memory)
    """

    def __init__(self, session_memory_store: SessionMemoryStore, summary_store: BusinessSummaryStore,
            language_model: BaseLanguageModel, *, max_token_limit: int = 1600, rollup_every_n_turns: int = 10,
            keep_last_messages: int = 4, compression_enabled: bool = True, compression_threshold: float = 0.8,
            compression_target: float = 0.6, compression_keep_recent: int = 3,
            max_summary_tokens: int = 1600,
            compression_strategy: Optional[MemoryCompressionProtocol] = None, ) -> None:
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
        self.session_memory_store = session_memory_store
        self.summary_store = summary_store
        self.language_model = language_model
        self.max_token_limit = max_token_limit
        self.rollup_every_n_turns = rollup_every_n_turns
        self.keep_last_messages = keep_last_messages
        self.compression_enabled = compression_enabled
        self.compression_threshold = compression_threshold
        self.compression_keep_recent = compression_keep_recent

        # Use injected compression strategy or create default
        if compression_strategy:
            self.compression_strategy = compression_strategy
        elif compression_enabled:
            self.compression_strategy = DefaultCompressionStrategy(language_model=language_model,
                max_token_limit=max_token_limit, compression_threshold=compression_threshold,
                compression_target=compression_target, compression_keep_recent=compression_keep_recent,
                rollup_every_n_turns=rollup_every_n_turns, keep_last_messages=keep_last_messages,
                max_summary_tokens=max_summary_tokens, )
        else:
            self.compression_strategy = None

    @log_operation(component="PersistenceCoordinator")
    async def persist_turn_async(self, *, business_id: str, session_id: str, user_id: Optional[str] = None,
                                 user_query: str, ai_response: str,
                                 langchain_memory: ConversationSummaryBufferMemory, mcp_context: MCPContext,
                                 session_context: Optional[SessionContext] = None) -> Dict[str, Any]:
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
            persist_start = time.time()

            # First persist session memory to get the turn count
            # Timeout prevents zombie threads if Redis/LLM hangs
            session_result = await asyncio.wait_for(
                asyncio.to_thread(self._persist_session_memory, langchain_memory, business_id, session_id, user_id,
                                  user_query, ai_response, session_context), timeout=20
                # 20s for session persistence (includes potential LLM summarization)
            )

            # Enrich the last AI message with turn metadata (tools used, documents referenced)
            # This makes summaries more informative — "analyzed clause 4.2 of contract.pdf"
            # instead of just "discussed contract clauses"
            turn_meta = self._extract_turn_metadata(mcp_context)
            if turn_meta:
                await asyncio.to_thread(
                    self._enrich_last_ai_message, business_id, session_id, user_id, turn_meta
                )

            # Get actual_turn_for_mongo (never resets) for business summary tracking
            # This is the true cumulative turn count, not affected by rollup resets
            actual_turn_for_mongo = session_result.get("actual_turn_for_mongo", session_result.get("total_turns", 0))
            rolling_summary = session_result.get("rolling_summary", "")
            conversation_history = langchain_memory.chat_memory.messages

            # Now persist business summaries with actual turn count and rolling summary
            # Timeout prevents zombie threads if MongoDB hangs
            summary_result = await asyncio.wait_for(
                asyncio.to_thread(self._persist_business_summaries, mcp_context, actual_turn_for_mongo,
                                  conversation_history, rolling_summary), timeout=15
                # 15s for business summary (NO LLM call, just MongoDB write)
            )

            persist_total_ms = (time.time() - persist_start) * 1000

            # Combine timing metrics from both operations
            timings = {"persist_total_ms": persist_total_ms, **session_result.get("timings", {}),
                       **summary_result.get("timings", {})}

            logger.info(f"Turn persistence completed successfully for session {session_id}",
                        extra={"business_id": business_id, "session_id": session_id, "session_result": session_result,
                               "summary_persisted": summary_result.get("summary_persisted", False), "timings": timings})

            return {"session_persisted": True, "summaries_updated": True,
                    "summary_persisted": summary_result.get("summary_persisted", False), "timings": timings,
                    **{k: v for k, v in session_result.items() if k not in ("timings", "rolling_summary")}}

        except Exception as e:
            logger.error(f"Failed to persist turn for session {session_id}: {str(e)}",
                         extra={"business_id": business_id, "session_id": session_id, "error_type": type(e).__name__},
                         exc_info=True)
            raise

    def _persist_session_memory(self, memory: ConversationSummaryBufferMemory, business_id: str, session_id: str,
                                user_id: Optional[str], user_text: str, ai_text: str, 
                                context: Optional[SessionContext] = None) -> Dict[str, Any]:
        """
        Persist session memory with unified compression/rollup logic.
        
        OPTIMIZED FLOW (max 1 LLM call per turn):
        ┌─────────────────────────────────────────────────────────────────────┐
        │ 1. Save user/AI exchange to Redis via LangChain adapter             │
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
        timings = {}

        # Step 1: Save to Redis via LangChain adapter
        redis_write_start = time.time()
        memory.save_context({"input": user_text}, {"output": ai_text})
        timings["redis_initial_write_ms"] = (time.time() - redis_write_start) * 1000

        # Step 2: Reload fresh context
        reload_start = time.time()
        latest_context = self.session_memory_store.load_context(business_id, session_id, user_id) or SessionContext(
            business_id=business_id, session_id=session_id, user_id=user_id, history=[], meta={})
        latest_context.meta = dict(latest_context.meta or {})
        timings["redis_reload_ms"] = (time.time() - reload_start) * 1000

        # Convert to LangChain messages
        langchain_messages: List[BaseMessage] = [self._to_langchain_message(msg) for msg in
            (latest_context.history or [])]

        # Calculate turn counts
        turn_count = int(latest_context.meta.get("turn_count", 0)) + 1
        total_turns = int(latest_context.meta.get("total_turns", 0)) + 1
        prior_summary = latest_context.meta.get("rolling_summary", "") or ""

        compression_applied = False
        rollup_applied = False
        summary_updated = False
        updated_summary = prior_summary

        # Step 3: Check if compression/rollup is needed (via strategy)
        if self.compression_strategy and langchain_messages:
            should_compress, reason = self.compression_strategy.should_compress(langchain_messages, turn_count)

            if should_compress:
                # Use compression strategy for unified compress+rollup
                compress_start = time.time()
                keep_count = min(self.compression_keep_recent, self.keep_last_messages)

                result = self.compression_strategy.compress_and_rollup(messages=langchain_messages,
                    prior_summary=prior_summary, keep_recent=keep_count, max_token_limit=self.max_token_limit, )

                updated_summary = result["summary"]
                compression_applied = result["compression_applied"]
                rollup_applied = result["rollup_applied"]
                summary_updated = result["summary_updated"]
                timings.update(result.get("timings", {}))

                # Save compressed history
                if result["retained_messages"]:
                    retained_ce_messages = [self._to_context_engine_message(msg) for msg in result["retained_messages"]]
                    latest_context.history = retained_ce_messages
                    self.session_memory_store.save_context(latest_context)

                # Reset turn count if rollup was triggered
                if reason == "turn_threshold_reached":
                    turn_count = 0

            elif turn_count % 5 == 0:
                # Rolling summary update (no full compression needed)
                summary_gen_start = time.time()
                updated_summary = self.compression_strategy.generate_rolling_summary(user_text, ai_text, prior_summary)
                summary_updated = True
                timings["summary_generation_ms"] = (time.time() - summary_gen_start) * 1000

        elif turn_count % 5 == 0 and not self.compression_strategy:
            # Fallback: rolling summary without compression strategy
            summary_gen_start = time.time()
            delta_messages: List[BaseMessage] = []
            if user_text:
                delta_messages.append(HumanMessage(content=user_text))
            if ai_text:
                delta_messages.append(AIMessage(content=ai_text))

            if delta_messages:
                temporary_memory = ConversationSummaryBufferMemory(llm=self.language_model, return_messages=True)
                updated_summary = temporary_memory.predict_new_summary(delta_messages, prior_summary)
                summary_updated = True

            timings["summary_generation_ms"] = (time.time() - summary_gen_start) * 1000

        # Step 4: Update metadata
        meta_update_start = time.time()
        meta_patch = {"turn_count": turn_count, "total_turns": total_turns, "rolling_summary": str(updated_summary)}
        self.session_memory_store.update_meta(business_id, session_id, meta_patch, user_id)
        timings["redis_meta_update_ms"] = (time.time() - meta_update_start) * 1000

        # Trim history if rollup was applied
        if rollup_applied:
            trim_start = time.time()
            self.session_memory_store.trim_history_keep_last(business_id, session_id, self.keep_last_messages, user_id)
            timings["redis_trim_history_ms"] = (time.time() - trim_start) * 1000

        return {"compression_applied": compression_applied, "rollup_applied": rollup_applied,
            "summary_updated": summary_updated, "turn_count": turn_count, "total_turns": total_turns,
            "actual_turn_for_mongo": total_turns, "rolling_summary": updated_summary, "timings": timings}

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

        timings = {}
        summary_persisted = False

        # Write to MongoDB every 5 turns (same cadence as rolling summary updates)
        should_persist = (total_turns % 5 == 0)

        if should_persist:
            mongo_start = time.time()

            # Reuse rolling_summary - NO separate LLM call needed
            # The rolling summary already captures conversation context and user intent
            summary_to_store = rolling_summary if rolling_summary else "No summary available yet"

            # Save last N raw messages for session restoration (Enhancement 3)
            # When Redis TTL expires and user returns, these messages provide
            # specific recall ("you found clause 4.2 has a $500K cap") instead of
            # just vague summary context ("you discussed contract clauses")
            recent_messages_for_restore = []
            if conversation_history:
                keep_count = min(self.keep_last_messages, len(conversation_history))
                for msg in conversation_history[-keep_count:]:
                    role = "human" if isinstance(msg, HumanMessage) else "ai"
                    content = getattr(msg, "content", "") or ""
                    recent_messages_for_restore.append({"role": role, "content": content})

            # Prepare summary dict for MongoDB
            mcp_context.response = {
                "session_summary": summary_to_store,
                "session_id": mcp_context.session_id,
                "turn_count": total_turns,
                "last_updated": time.time(),
                "recent_messages": recent_messages_for_restore,
            }

            # Write to MongoDB
            self.summary_store.update_summaries(mcp_context)
            timings["mongo_write_ms"] = (time.time() - mongo_start) * 1000
            summary_persisted = True
        else:
            timings["mongo_write_ms"] = 0.0

        return {"timings": timings, "summary_persisted": summary_persisted}

    @staticmethod
    def _extract_turn_metadata(mcp_context: MCPContext) -> Dict[str, Any]:
        """
        Extract structured metadata from the current turn's MCP context.
        
        This metadata enriches the AI message in session history, making
        rolling summaries more informative. Vertical-agnostic — works for
        any professional domain.
        
        Args:
            mcp_context: MCP context containing request and tool results
            
        Returns:
            Dict with tools_used, documents_referenced, and domain
        """
        meta = {}

        # Tools that were executed this turn
        retrieved_chunks = getattr(mcp_context, "retrieved_chunks", None)
        active_tools = getattr(mcp_context.request, "active_tools", None)
        if active_tools:
            meta["tools_used"] = active_tools

        # Documents referenced (from request filters or filenames)
        filters = getattr(mcp_context.request, "filters", None) or {}
        doc_id = filters.get("document_id")
        if doc_id:
            meta["document_id"] = doc_id

        doc_filenames = getattr(mcp_context.request, "document_filenames", None)
        if doc_filenames:
            meta["documents_referenced"] = doc_filenames[:5]  # Cap to avoid bloat

        # Domain context
        domain = getattr(mcp_context.request, "domain", None)
        if domain and domain != "all":
            meta["domain"] = domain

        return meta

    def _enrich_last_ai_message(self, business_id: str, session_id: str,
                                 user_id: Optional[str], turn_meta: Dict[str, Any]) -> None:
        """
        Enrich the last AI message in Redis with turn metadata.
        
        Loads the session, updates the last AI message's meta field,
        and saves back. This is a best-effort operation — if it fails,
        the message is still saved without metadata.
        
        Args:
            business_id: Business identifier
            session_id: Session identifier
            user_id: Optional user identifier
            turn_meta: Metadata to attach to the last AI message
        """
        try:
            context = self.session_memory_store.load_context(business_id, session_id, user_id)
            if not context or not context.history:
                return

            # Find the last AI message and enrich it
            for msg in reversed(context.history):
                if msg.role in ("ai", "assistant"):
                    msg.meta = {**(msg.meta or {}), **turn_meta}
                    break

            self.session_memory_store.save_context(context)
        except Exception as e:
            # Best-effort — don't fail the turn persistence
            logger.warning(f"Failed to enrich AI message with metadata: {e}")

    @staticmethod
    def _to_langchain_message(message: CEChatMessage) -> BaseMessage:
        """
        Convert Context Engine message to LangChain message format.
        
        Args:
            message: Context Engine ChatMessage instance
            
        Returns:
            BaseMessage: Corresponding LangChain message (HumanMessage, AIMessage, or SystemMessage)
        """
        role = (message.role or "").lower()
        if role in ("human", "user"):
            return HumanMessage(content=message.content or "")
        if role in ("ai", "assistant"):
            return AIMessage(content=message.content or "")
        if role == "system":
            return SystemMessage(content=message.content or "")
        return AIMessage(content=message.content or "")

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
            return CEChatMessage(role="human", content=message.content or "", meta={})
        if isinstance(message, AIMessage):
            return CEChatMessage(role="ai", content=message.content or "", meta={})
        if isinstance(message, SystemMessage):
            return CEChatMessage(role="system", content=message.content or "", meta={})
        return CEChatMessage(role="ai", content=getattr(message, "content", "") or "", meta={})
