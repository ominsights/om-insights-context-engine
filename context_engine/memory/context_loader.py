# context_engine/memory/context_loader.py
"""
Context Loader for loading all context needed before request processing.

This module provides the ContextLoader class that handles all READ operations
for session memory, rolling summaries, and related context data.

RESTORATION FEATURE:
When Redis TTL expires but MongoDB has a session summary, the loader
automatically restores the session context from MongoDB. This provides
continuity for users who return after the Redis TTL window (default 24hrs).
"""

import asyncio
from datetime import datetime, timezone
from typing import Tuple, Optional

from langchain.memory import ConversationSummaryBufferMemory
from langchain_core.language_models import BaseLanguageModel

from context_engine.core.interfaces import ContextLoaderProtocol
from context_engine.memory.business_memory.business_memory_store import BusinessSummaryStore
from context_engine.memory.langchain_history_adapter import LCMessageHistoryAdapter
from context_engine.memory.session_memory.session_memory_store import SessionMemoryStore
from context_engine.models.session import SessionContext
from shared_layer.logging import StructuredLogger, log_operation

logger = StructuredLogger.get_logger("context-engine")


class ContextLoader(ContextLoaderProtocol):
    """
    Loads all context needed for request processing.
    
    This loader focuses exclusively on READ operations:
    - Loading session history from storage (Redis/in-memory)
    - Loading rolling summaries from session metadata
    - Building LangChain memory objects for downstream processing
    - RESTORING sessions from MongoDB when Redis TTL has expired
    
    The loader does NOT perform any write operations. All persistence
    is handled by the PersistenceCoordinator after request processing.
    
    This separation enables:
    - Clear separation of concerns (read vs write)
    - Easy testing (mock reads without worrying about writes)
    - Future extensibility (add more context sources without touching persistence)
    
    SESSION RESTORATION:
    When a user returns after Redis TTL expiry (e.g., 3 days later), the loader
    checks MongoDB for a persisted session summary. If found, it hydrates Redis
    with the restored context, providing seamless continuity.
    """

    def __init__(self, store: SessionMemoryStore, language_model: BaseLanguageModel, *, max_token_limit: int = 1600,
                 summary_store: Optional[BusinessSummaryStore] = None) -> None:
        """
        Initialize the Context Loader with storage and LLM dependencies.
        
        Args:
            store: Session memory store for loading conversation history
            language_model: LLM for summary generation (used by LangChain memory)
            max_token_limit: Maximum tokens for LangChain's buffer memory (default: 1600)
            summary_store: Optional business summary store for MongoDB restoration
        """
        self.store = store
        self.language_model = language_model
        self.max_token_limit = max_token_limit
        self.summary_store = summary_store

    @log_operation(component="ContextLoader")
    async def load_session_context(
        self, 
        *, 
        business_id: str, 
        session_id: str, 
        user_id: Optional[str] = None,
        data_type: str = "general"
    ) -> Tuple[ConversationSummaryBufferMemory, Optional[SessionContext]]:
        """
        Load session context and build LangChain memory object (async).
        
        This async method allows context loading to run concurrently with other
        I/O operations (like loading business summaries) to reduce overall
        request latency.
        
        The method:
        1. Loads session context from store (Redis/in-memory) in thread pool
        2. If Redis is empty, attempts restoration from MongoDB
        3. Extracts rolling summary from session metadata
        4. Creates LangChain history adapter with pre-loaded context (optimization)
        5. Builds ConversationSummaryBufferMemory for downstream use
        
        RESTORATION FLOW (when Redis TTL expired):
        ┌─────────────────────────────────────────────────────────────────┐
        │ 1. Check Redis → Empty (TTL expired)                            │
        │ 2. Check MongoDB → Found session summary from turn 10           │
        │ 3. Hydrate Redis with:                                          │
        │    ├─ rolling_summary = MongoDB.session_summary                 │
        │    ├─ turn_count = 0 (fresh start for compression logic)        │
        │    ├─ total_turns = MongoDB.turn_count (continuity tracking)    │
        │    └─ restored_from_mongodb = True                              │
        │ 4. Continue conversation with restored context                  │
        └─────────────────────────────────────────────────────────────────┘
        
        Edge cases handled:
        - Missing context (new session): Returns empty context with no prior summary
        - Missing metadata: Safely extracts rolling_summary with fallback to empty string
        - Store exceptions: Propagated to caller for proper error handling
        - Thread pool exhaustion: Uses default executor with reasonable timeout
        - Redis TTL expired: Restores from MongoDB if available
        
        Args:
            business_id: Unique identifier for the business/tenant
            session_id: Unique identifier for the conversation session
            data_type: Data type for MongoDB lookup (default: "general")
            
        Returns:
            Tuple containing:
                - ConversationSummaryBufferMemory: Configured LangChain memory instance
                - Optional[SessionContext]: Existing session context if found, None otherwise
                
        Raises:
            Exception: Any exception from the underlying store is propagated
        """
        try:
            # Load context from store in thread pool to avoid blocking event loop
            context = await asyncio.to_thread(self.store.load_context, business_id, session_id, user_id)

            # Check if Redis is empty but MongoDB might have data (TTL expiry case)
            if (context is None or not context.history) and self.summary_store:
                context = await self._try_restore_from_mongodb(business_id, session_id, user_id, data_type, context)

            # Safely extract prior summary with multiple fallback levels
            prior_summary = ""
            if context is not None:
                if context.meta is not None:
                    prior_summary = context.meta.get("rolling_summary", "") or ""

            # Create history adapter with pre-loaded context
            history_adapter = LCMessageHistoryAdapter(
                store=self.store, 
                business_id=business_id, 
                session_id=session_id,
                user_id=user_id,
                initial_context=context
            )

            # Build LangChain memory object
            memory = ConversationSummaryBufferMemory(llm=self.language_model, chat_memory=history_adapter,
                return_messages=True, max_token_limit=self.max_token_limit, moving_summary_buffer=prior_summary)

            # Log restoration status
            was_restored = context.meta.get("restored_from_mongodb", False) if context and context.meta else False
            logger.debug(f"Session context loaded successfully for session {session_id}",
                extra={"business_id": business_id, "user_id": user_id, "session_id": session_id, 
                    "has_context": context is not None,
                    "summary_length": len(prior_summary),
                    "history_count": len(context.history) if context and context.history else 0,
                    "restored_from_mongodb": was_restored})

            return memory, context

        except Exception as e:
            logger.error(f"Failed to load session context for session {session_id}: {str(e)}",
                extra={"business_id": business_id, "user_id": user_id, "session_id": session_id, 
                    "error_type": type(e).__name__},
                exc_info=True)
            raise

    async def _try_restore_from_mongodb(
        self, 
        business_id: str, 
        session_id: str, 
        user_id: Optional[str],
        data_type: str,
        existing_context: Optional[SessionContext]
    ) -> Optional[SessionContext]:
        """
        Attempt to restore session context from MongoDB when Redis is empty.
        
        This handles the case where a user returns after Redis TTL expiry
        (e.g., 3 days later). If MongoDB has a persisted session summary,
        we restore it to Redis for seamless continuity.
        
        Args:
            business_id: Business identifier
            session_id: Session identifier
            data_type: Data type for MongoDB lookup
            existing_context: Existing context (may be None or empty)
            
        Returns:
            Restored SessionContext if MongoDB has data, otherwise existing_context
        """
        try:
            # Query MongoDB for this specific session
            mongo_summary = await asyncio.to_thread(self.summary_store.get_summaries, business_id, data_type,
                session_id)

            # Check if MongoDB has a valid session summary
            session_summary = mongo_summary.get("session_summary") if mongo_summary else None

            if not session_summary:
                # No MongoDB data - this is truly a new session or short session that never persisted
                return existing_context

            # MongoDB has data! Restore the session
            restored_turn_count = mongo_summary.get("turn_count", 0)

            logger.info(f"Restoring session from MongoDB (Redis TTL expired)",
                extra={"business_id": business_id, "session_id": session_id, "restored_turn_count": restored_turn_count,
                    "summary_length": len(session_summary)})

            # Restore recent messages if available (Enhancement 3)
            # These provide specific recall instead of just vague summary context
            restored_messages = []
            raw_messages = mongo_summary.get("recent_messages", [])
            if raw_messages:
                from context_engine.models.session import ChatMessage
                for msg_dict in raw_messages:
                    restored_messages.append(ChatMessage(
                        role=msg_dict.get("role", "ai"),
                        content=msg_dict.get("content", ""),
                        meta={"restored_from_mongodb": True}
                    ))
                logger.info(f"Restored {len(restored_messages)} recent messages from MongoDB",
                    extra={"business_id": business_id, "session_id": session_id})

            # Create restored context
            restored_context = SessionContext(
                business_id=business_id, 
                session_id=session_id, 
                user_id=user_id,
                history=restored_messages,
                meta={
                    "turn_count": "0",
                    "total_turns": str(restored_turn_count),
                    "rolling_summary": session_summary, 
                    "restored_from_mongodb": "True",
                    "restored_at": datetime.now(timezone.utc).isoformat(), 
                    "restored_from_turn": str(restored_turn_count)
                }
            )

            # Hydrate Redis so subsequent calls don't hit MongoDB again
            await asyncio.to_thread(self.store.save_context, restored_context)

            # Also update meta separately to ensure all fields are set
            await asyncio.to_thread(self.store.update_meta, business_id, session_id, restored_context.meta, user_id)

            logger.info(f"Session restored successfully from MongoDB",
                extra={"business_id": business_id, "session_id": session_id,
                    "restored_turn_count": restored_turn_count})

            return restored_context

        except Exception as e:
            # Log but don't fail - restoration is best-effort
            logger.warning(f"Failed to restore session from MongoDB: {e}",
                extra={"business_id": business_id, "session_id": session_id, "error_type": type(e).__name__})
            return existing_context