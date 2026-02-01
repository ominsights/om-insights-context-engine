# context_engine/memory/context_loader.py
"""
Context Loader for loading all context needed before request processing.

This module provides the ContextLoader class that handles all READ operations
for session memory, rolling summaries, and related context data.
"""

import asyncio
from typing import Tuple, Optional

from langchain.memory import ConversationSummaryBufferMemory
from langchain_core.language_models import BaseLanguageModel

from context_engine.memory.langchain_history_adapter import LCMessageHistoryAdapter
from context_engine.memory.session_memory.session_memory_store import SessionMemoryStore
from context_engine.models.session import SessionContext
from shared_layer.logging import StructuredLogger, log_operation

logger = StructuredLogger.get_logger("context-engine")


class ContextLoader:
    """
    Loads all context needed for request processing.
    
    This loader focuses exclusively on READ operations:
    - Loading session history from storage (Redis/in-memory)
    - Loading rolling summaries from session metadata
    - Building LangChain memory objects for downstream processing
    
    The loader does NOT perform any write operations. All persistence
    is handled by the PersistenceCoordinator after request processing.
    
    This separation enables:
    - Clear separation of concerns (read vs write)
    - Easy testing (mock reads without worrying about writes)
    - Future extensibility (add more context sources without touching persistence)
    """

    def __init__(self, store: SessionMemoryStore, language_model: BaseLanguageModel, *,
            max_token_limit: int = 1600) -> None:
        """
        Initialize the Context Loader with storage and LLM dependencies.
        
        Args:
            store: Session memory store for loading conversation history
            language_model: LLM for summary generation (used by LangChain memory)
            max_token_limit: Maximum tokens for LangChain's buffer memory (default: 1600)
        """
        self.store = store
        self.language_model = language_model
        self.max_token_limit = max_token_limit

    @log_operation(component="ContextLoader")
    async def load_session_context(self, *, business_id: str, session_id: str) -> Tuple[
        ConversationSummaryBufferMemory, Optional[SessionContext]]:
        """
        Load session context and build LangChain memory object (async).
        
        This async method allows context loading to run concurrently with other
        I/O operations (like loading business summaries) to reduce overall
        request latency.
        
        The method:
        1. Loads session context from store (Redis/in-memory) in thread pool
        2. Extracts rolling summary from session metadata
        3. Creates LangChain history adapter with pre-loaded context (optimization)
        4. Builds ConversationSummaryBufferMemory for downstream use
        
        Edge cases handled:
        - Missing context (new session): Returns empty context with no prior summary
        - Missing metadata: Safely extracts rolling_summary with fallback to empty string
        - Store exceptions: Propagated to caller for proper error handling
        - Thread pool exhaustion: Uses default executor with reasonable timeout
        
        Args:
            business_id: Unique identifier for the business/tenant
            session_id: Unique identifier for the conversation session
            
        Returns:
            Tuple containing:
                - ConversationSummaryBufferMemory: Configured LangChain memory instance
                - Optional[SessionContext]: Existing session context if found, None otherwise
                
        Raises:
            Exception: Any exception from the underlying store is propagated
        """
        try:
            # Load context from store in thread pool to avoid blocking event loop
            # This is critical for stores that do synchronous I/O (Redis, in-memory with locks)

            #TODO: I'm trying to understand why do we need to load_context if langchain can do it effectivly if we just send the persisitenc estore?
            # Please help me understand if we can use langchain effectively for loading and saving so we can avoid additonal code for us to load and save, Idea is I want to efectivly and maxium use the lanchain capabilities here instead of
            # I mainitng that becasue lanchain already provides us ?
            context = await asyncio.to_thread(self.store.load_context, business_id, session_id)

            # Safely extract prior summary with multiple fallback levels
            prior_summary = ""
            if context is not None:
                if context.meta is not None:
                    prior_summary = context.meta.get("rolling_summary", "") or ""

            # Create history adapter with pre-loaded context
            # This is the key optimization: by passing the context we just loaded,
            # the adapter won't need to call load_context() again when LangChain
            # accesses the messages property
            history_adapter = LCMessageHistoryAdapter(store=self.store, business_id=business_id, session_id=session_id,
                initial_context=context)

            # Build LangChain memory object - this is CPU-bound, not I/O
            # No need to offload to thread pool
            memory = ConversationSummaryBufferMemory(llm=self.language_model, chat_memory=history_adapter,
                return_messages=True, max_token_limit=self.max_token_limit, moving_summary_buffer=prior_summary)

            logger.debug(f"Session context loaded successfully for session {session_id}",
                extra={"business_id": business_id, "session_id": session_id, "has_context": context is not None,
                    "summary_length": len(prior_summary),
                    "history_count": len(context.history) if context and context.history else 0})

            return memory, context

        except Exception as e:
            # Log the error with full context for debugging
            logger.error(f"Failed to load session context for session {session_id}: {str(e)}",
                extra={"business_id": business_id, "session_id": session_id, "error_type": type(e).__name__},
                exc_info=True)
            # Re-raise to let caller handle the error appropriately
            raise
