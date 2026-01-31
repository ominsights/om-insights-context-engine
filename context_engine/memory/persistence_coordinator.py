# context_engine/memory/persistence_coordinator.py
"""
Persistence Coordinator for handling all post-turn data persistence.

This module provides the PersistenceCoordinator class that orchestrates
all WRITE operations after request processing completes.

PIVOT ENHANCEMENT:
- Added query cache population after full pipeline responses
- Cache is populated asynchronously (fire-and-forget)
- Enables Tier 1 cache hits for future similar queries
"""

import asyncio
from typing import Optional, Dict, Any, List

from langchain.memory import ConversationSummaryBufferMemory
from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage

from context_engine.memory.business_memory.business_memory_store import BusinessSummaryStore
from context_engine.memory.intelligent_compressor import IntelligentMemoryCompressor
from context_engine.memory.session_memory.session_memory_store import SessionMemoryStore
from context_engine.models.mcp_context import MCPContext
from context_engine.models.session import SessionContext, ChatMessage as CEChatMessage
from shared_layer.logging import StructuredLogger, log_operation

logger = StructuredLogger.get_logger("context-engine")

#TODO: I want to make sure this persitence co-ordinator is robuts beacsue subsequent fetches and relevence is depndent on it.
# so I also want to make sur instead of we handling this save context to redis store and all lets see if we can off load lot of this with out lossing the fucntionalty we have to lanchain components if available...
# The idea is we should not losse fucntionality but make sure we achive 100% relevnace and persitance but offload to lanchain components if availble
class PersistenceCoordinator:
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
    - Intelligent memory compression when token budget is exceeded
    - Deterministic rollup of conversation history at fixed intervals
    - Cross-turn persistence using external store (not LangChain's in-process memory)
    """

    def __init__(self, session_memory_store: SessionMemoryStore, summary_store: BusinessSummaryStore,
                 language_model: BaseLanguageModel, *, max_token_limit: int = 1600, rollup_every_n_turns: int = 10,
                 keep_last_messages: int = 4, compression_enabled: bool = True, compression_threshold: float = 0.8,
                 compression_target: float = 0.6, compression_keep_recent: int = 3) -> None:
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
        """
        self.session_memory_store = session_memory_store
        self.summary_store = summary_store
        self.language_model = language_model
        self.max_token_limit = max_token_limit
        self.rollup_every_n_turns = rollup_every_n_turns
        self.keep_last_messages = keep_last_messages

        # Intelligent compression settings
        self.compression_enabled = compression_enabled
        self.compression_threshold = compression_threshold
        self.compression_keep_recent = compression_keep_recent

        # Initialize intelligent compressor if enabled
        if self.compression_enabled:
            self.compressor = IntelligentMemoryCompressor(llm=language_model, compression_target=compression_target)
        else:
            self.compressor = None

    @log_operation(component="PersistenceCoordinator")
    async def persist_turn_async(self, *, business_id: str, session_id: str, user_query: str, ai_response: str,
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
            session_result = await asyncio.to_thread(self._persist_session_memory, langchain_memory, business_id,
                                                     session_id, user_query, ai_response, session_context)

            # Get actual_turn_for_mongo (never resets) for business summary tracking
            # This is the true cumulative turn count, not affected by rollup resets
            actual_turn_for_mongo = session_result.get("actual_turn_for_mongo", session_result.get("total_turns", 0))
            conversation_history = langchain_memory.chat_memory.messages

            # Now persist business summaries with actual turn count and history
            summary_result = await asyncio.to_thread(self._persist_business_summaries, mcp_context, actual_turn_for_mongo,
                                                     conversation_history)

            persist_total_ms = (time.time() - persist_start) * 1000

            # Combine timing metrics from both operations
            timings = {"persist_total_ms": persist_total_ms, **session_result.get("timings", {}),
                       **summary_result.get("timings", {})}

            logger.info(f"Turn persistence completed successfully for session {session_id}",
                        extra={"business_id": business_id, "session_id": session_id, "session_result": session_result,
                               "summary_generated": summary_result.get("summary_generated", False), "timings": timings})

            return {"session_persisted": True, "summaries_updated": True,
                    "summary_generated": summary_result.get("summary_generated", False), "timings": timings,
                    **{k: v for k, v in session_result.items() if k != "timings"}}

        except Exception as e:
            logger.error(f"Failed to persist turn for session {session_id}: {str(e)}",
                         extra={"business_id": business_id, "session_id": session_id, "error_type": type(e).__name__},
                         exc_info=True)
            raise

    def _persist_session_memory(self, memory: ConversationSummaryBufferMemory, business_id: str, session_id: str,
                                user_text: str, ai_text: str, context: Optional[SessionContext] = None) -> Dict[
        str, Any]:
        """
        Persist session memory with compression and rollup logic.
        
        This method handles the complete session memory persistence lifecycle:
        1. Saves the user/AI exchange to memory via LangChain adapter
        2. Reloads fresh context to avoid stale data conflicts
        3. Checks if intelligent compression is needed based on token budget
        4. If compression triggered, compresses older messages while preserving recent ones
        5. Updates rolling summary with the current turn or compressed content
        6. Checks if rollup is needed based on turn count
        7. If rollup triggered, summarizes older messages and trims history
        8. Persists updated metadata (summary and turn count) to storage
        
        This is the same logic as the old MemoryCoordinator.after_turn() method,
        just moved to the persistence layer for better separation of concerns.
        
        Args:
            memory: LangChain memory instance for the session
            business_id: Unique identifier for the business/tenant
            session_id: Unique identifier for the conversation session
            user_text: User's message in this turn
            ai_text: AI's response in this turn
            context: Optional existing session context (unused, kept for compatibility)
            
        Returns:
            Dictionary containing persistence metrics:
                - compression_applied: Whether compression was triggered
                - rollup_applied: Whether rollup was triggered
                - turn_count: Current turn count after persistence
                - timings: Sub-timers for each operation (ms)
        """
        import time

        timings = {}
        summary_skipped = False

        # Timer: Initial Redis write (save_context)
        redis_write_start = time.time()
        # Let LangChain memory handle the write through our adapter
        # This ensures consistency with LangChain's internal state management
        memory.save_context({"input": user_text}, {"output": ai_text})
        timings["redis_initial_write_ms"] = (time.time() - redis_write_start) * 1000

        # Timer: Context reload
        reload_start = time.time()
        # Reload to get the freshest state including the messages we just saved
        # This prevents race conditions where concurrent requests might have updated the history
        latest_context = self.session_memory_store.load_context(business_id, session_id) or SessionContext(
            business_id=business_id, session_id=session_id, history=[], meta={})
        latest_context.meta = dict(latest_context.meta or {})
        timings["redis_reload_ms"] = (time.time() - reload_start) * 1000

        # Convert to LangChain messages for compression check
        langchain_messages: List[BaseMessage] = [self._to_langchain_message(message) for message in
                                                 (latest_context.history or [])]

        compression_applied = False
        rollup_applied = False

        # Check if intelligent compression is needed (token budget exceeded)
        if (self.compression_enabled and self.compressor and len(langchain_messages) > self.compression_keep_recent):

            # Count tokens in current history
            current_token_count = self.compressor._count_message_tokens(langchain_messages)
            token_budget_threshold = int(self.max_token_limit * self.compression_threshold)

            # Trigger compression if we exceed 80% of token budget
            if current_token_count >= token_budget_threshold:
                # Timer: Compression generation
                compression_start = time.time()
                # Compress the history
                compressed_result = self.compressor.compress_history(langchain_messages,
                                                                     keep_recent=self.compression_keep_recent)
                timings["compression_generation_ms"] = (time.time() - compression_start) * 1000

                # Update the rolling summary with compressed content
                prior_summary = latest_context.meta.get("rolling_summary", "") or ""
                if compressed_result.summary:
                    # Combine prior summary with new compressed summary
                    if prior_summary:
                        updated_summary = f"{prior_summary}\n\n{compressed_result.summary}"
                    else:
                        updated_summary = compressed_result.summary
                    latest_context.meta["rolling_summary"] = updated_summary

                # Replace history with only the retained messages
                # Convert back to CEChatMessage format
                retained_ce_messages = [self._to_context_engine_message(msg) for msg in
                                        compressed_result.retained_messages]

                # Timer: Redis write after compression
                redis_compress_write_start = time.time()
                # Update the store with compressed history
                latest_context.history = retained_ce_messages
                self.session_memory_store.save_context(latest_context)
                timings["redis_compression_write_ms"] = (time.time() - redis_compress_write_start) * 1000

                # Store compression metrics
                latest_context.meta["last_compression_ratio"] = compressed_result.compression_ratio
                latest_context.meta["last_compression_timestamp"] = str(compressed_result.original_token_count)

                compression_applied = True

                # Skip the normal rolling summary update since we just compressed
                # Continue with turn count management
                turn_count = int(latest_context.meta.get("turn_count", 0)) + 1
                total_turns = int(latest_context.meta.get("total_turns", 0)) + 1  # Never resets
                actual_turn_for_mongo = total_turns  # For MongoDB tracking

                # Timer: Redis metadata update
                redis_meta_start = time.time()
                latest_context.meta["turn_count"] = turn_count
                latest_context.meta["total_turns"] = total_turns
                self.session_memory_store.update_meta(business_id, session_id, latest_context.meta)
                timings["redis_meta_update_ms"] = (time.time() - redis_meta_start) * 1000

                return {"compression_applied": compression_applied, "rollup_applied": rollup_applied,
                        "turn_count": turn_count, "total_turns": total_turns, 
                        "actual_turn_for_mongo": actual_turn_for_mongo, "timings": timings}

        # SMART SUMMARY: Only generate every N turns to save 4+ seconds
        # Skip summary generation for most turns - only do it periodically
        turn_count_for_summary = int((latest_context.meta or {}).get("turn_count", 0)) + 1
        should_generate_summary = (turn_count_for_summary % 5 == 0)  # Every 5 turns

        if should_generate_summary:
            # Timer: Summary generation (incremental)
            summary_gen_start = time.time()
            # Update the rolling summary incrementally with only the current turn
            # We do this incrementally rather than re-summarizing everything to avoid exponential cost growth
            prior_summary = latest_context.meta.get("rolling_summary", "") or ""
            delta_messages: List[BaseMessage] = []
            if user_text:
                delta_messages.append(HumanMessage(content=user_text))
            if ai_text:
                delta_messages.append(AIMessage(content=ai_text))

            updated_summary = prior_summary
            if delta_messages:
                # Use a temporary memory instance to avoid polluting the main memory state
                temporary_memory = ConversationSummaryBufferMemory(llm=self.language_model, return_messages=True)
                updated_summary = temporary_memory.predict_new_summary(delta_messages, prior_summary)
            timings["summary_generation_ms"] = (time.time() - summary_gen_start) * 1000
        else:
            # Skip summary generation - just keep the existing one
            updated_summary = latest_context.meta.get("rolling_summary", "") or ""
            summary_skipped = True
            timings["summary_generation_ms"] = 0.0

        # Check if we've hit the rollup threshold to prevent unbounded history growth
        # Using a deterministic turn count ensures predictable behavior across instances
        turn_count = int((latest_context.meta or {}).get("turn_count", 0)) + 1
        total_turns = int((latest_context.meta or {}).get("total_turns", 0)) + 1  # Never resets - for MongoDB tracking
        rolled_summary: Optional[str] = None
        
        # Store the actual turn number BEFORE any rollup reset
        actual_turn_for_mongo = total_turns

        if turn_count >= self.rollup_every_n_turns:
            # Timer: Rollup generation
            rollup_gen_start = time.time()
            # Convert to LangChain format for summarization
            langchain_messages: List[BaseMessage] = [self._to_langchain_message(message) for message in
                                                     (latest_context.history or [])]
            cutoff_index = max(0, len(langchain_messages) - self.keep_last_messages)
            older_messages = langchain_messages[:cutoff_index]

            if older_messages:
                # Summarize the older messages into the rolling summary to compress context
                # This allows us to maintain long-term context without keeping full message history
                temporary_rollup_memory = ConversationSummaryBufferMemory(llm=self.language_model, return_messages=True)
                rolled_summary = temporary_rollup_memory.predict_new_summary(older_messages, updated_summary)
                rollup_applied = True
            timings["rollup_generation_ms"] = (time.time() - rollup_gen_start) * 1000

            # Reset the turn counter to start the next rollup cycle
            turn_count = 0

        # Timer: Final metadata update
        meta_update_start = time.time()
        # Persist only the metadata changes to avoid expensive full history rewrites
        # The history itself was already saved via the LangChain adapter
        meta_patch = {"turn_count": turn_count, "total_turns": total_turns}
        if rollup_applied and rolled_summary is not None:
            meta_patch["rolling_summary"] = str(rolled_summary)
        else:
            meta_patch["rolling_summary"] = str(updated_summary)

        self.session_memory_store.update_meta(business_id, session_id, meta_patch)
        timings["redis_final_meta_update_ms"] = (time.time() - meta_update_start) * 1000

        # Trim the history in storage to match our keep_last_messages policy
        # This is done separately to avoid loading and re-saving the entire history
        if rollup_applied:
            trim_start = time.time()
            self.session_memory_store.trim_history_keep_last(business_id, session_id, self.keep_last_messages)
            timings["redis_trim_history_ms"] = (time.time() - trim_start) * 1000

        return {"compression_applied": compression_applied, "rollup_applied": rollup_applied, "turn_count": turn_count,
                "total_turns": total_turns, "actual_turn_for_mongo": actual_turn_for_mongo, 
                "summary_skipped": summary_skipped, "timings": timings}

    def _persist_business_summaries(self, mcp_context: MCPContext, total_turns: int,
                                    conversation_history: List[BaseMessage]) -> Dict[str, Any]:
        """
        Persist business summaries to long-term storage (MongoDB).
        
        This method generates and updates business-level insights about user intent
        that persist across sessions. These summaries help business owners understand
        what users are looking for to make better decisions.
        
        Business summaries are generated every N turns (configurable, default 5) to
        capture evolving user intent throughout the conversation.
        
        Args:
            mcp_context: MCP context containing request, response, and metadata
            total_turns: Total cumulative turn count for the session (never resets)
            conversation_history: Full conversation history for intent analysis
            
        Returns:
            Dictionary containing timing metrics:
                - timings: Sub-timers for MongoDB operations (ms)
                - summary_generated: Whether a new summary was generated this turn
        """
        import time

        timings = {}
        summary_generated = False

        # Only generate business summaries every 5 turns (same cadence as rolling summaries)
        should_generate_business_summary = (total_turns % 5 == 0)

        if should_generate_business_summary and conversation_history:
            # Timer: Business summary generation
            business_summary_start = time.time()

            # Generate user intent summary from conversation history
            intent_summary = self._generate_user_intent_summary(conversation_history)

            # Prepare summary dict for MongoDB - use total_turns (never resets)
            mcp_context.response = {"user_intent_summary": intent_summary, "session_id": mcp_context.session_id,
                                    "turn_count": total_turns, "last_updated": time.time()}

            timings["business_summary_generation_ms"] = (time.time() - business_summary_start) * 1000
            summary_generated = True

            # Timer: MongoDB write
            mongo_write_start = time.time()
            self.summary_store.update_summaries(mcp_context)
            timings["mongo_write_ms"] = (time.time() - mongo_write_start) * 1000
        else:
            # Skip business summary generation for this turn
            timings["business_summary_generation_ms"] = 0.0
            timings["mongo_write_ms"] = 0.0

        return {"timings": timings, "summary_generated": summary_generated}

    def _generate_user_intent_summary(self, conversation_history: List[BaseMessage]) -> str:
        """
        Generate a concise summary of user intent from conversation history.
        
        This summary captures what the user is trying to accomplish, what information
        they're seeking, and what problems they're trying to solve. This helps business
        owners understand user needs and make better decisions.
        
        Args:
            conversation_history: List of conversation messages (HumanMessage, AIMessage)
            
        Returns:
            String summary of user intent and information needs
        """
        # Build a prompt to extract user intent
        intent_prompt = """Analyze this conversation and provide a concise summary of the user's intent and information needs.
Focus on:
- What is the user trying to accomplish?
- What information are they seeking?
- What problems are they trying to solve?
- What products/services are they interested in?

Keep the summary concise (2-3 sentences) and business-focused.

Conversation:
"""

        # Add conversation messages to prompt
        for msg in conversation_history[-10:]:  # Last 10 messages for context
            role = "User" if isinstance(msg, HumanMessage) else "Assistant"
            content = msg.content[:500] if msg.content else ""  # Truncate long messages
            intent_prompt += f"\n{role}: {content}"

        intent_prompt += "\n\nUser Intent Summary:"

        # Generate summary using LLM
        try:
            summary_response = self.language_model.invoke([SystemMessage(content=intent_prompt)])
            return summary_response.content if hasattr(summary_response, 'content') else str(summary_response)
        except Exception as e:
            logger.error(f"Failed to generate user intent summary: {str(e)}", exc_info=True)
            # Fallback: simple extraction of user queries
            user_queries = [msg.content for msg in conversation_history if isinstance(msg, HumanMessage)]
            return f"User asked about: {'; '.join(user_queries[-3:])}"  # Last 3 queries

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
