from typing import Tuple, Optional, List, Any
from langchain.memory import ConversationSummaryBufferMemory
from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage

from context_engine.memory.langchain_history_adapter import LCMessageHistoryAdapter
from context_engine.memory.session_memory.session_memory_store import SessionMemoryStore
from context_engine.models.session import SessionContext, ChatMessage as CEChatMessage


class MemoryCoordinator:
    """
    Coordinates session memory lifecycle and rolling summary management.
    
    This coordinator manages the complete memory lifecycle for conversations:
    - Loads session history and rolling summaries from persistent storage
    - Integrates with LangChain's ConversationSummaryBufferMemory
    - Performs deterministic rollup of conversation history at fixed intervals
    - Persists updated summaries and trimmed history back to storage
    
    Key features:
    - Cross-turn persistence using external store (not LangChain's in-process memory)
    - Rolling summary stored in session metadata (portable across instances)
    - Deterministic pruning every N turns (not just token-based thresholds)
    - Fresh reload before writes to prevent stale history conflicts
    - Schema adapters to keep application types and LangChain types separate
    
    The coordinator ensures conversation context is maintained efficiently
    while preventing unbounded memory growth through periodic summarization
    and history trimming.
    """

    def __init__(
        self,
        store: SessionMemoryStore,
        language_model: BaseLanguageModel,
        *,
        max_token_limit: int = 1600,
        rollup_every_n_turns: int = 10,
        keep_last_messages: int = 4,
    ) -> None:
        """
        Initialize the Memory Coordinator with storage and summarization settings.
        
        Args:
            store: Session memory store for persisting conversation history
            language_model: LLM for generating conversation summaries
            max_token_limit: Maximum tokens for LangChain's buffer memory (default: 1600)
            rollup_every_n_turns: Number of turns before triggering history rollup (default: 10)
            keep_last_messages: Number of recent messages to keep after rollup (default: 4)
        """
        self.store = store
        self.language_model = language_model
        self.max_token_limit = max_token_limit
        self.rollup_every_n_turns = rollup_every_n_turns
        self.keep_last_messages = keep_last_messages

    def build(self, *, business_id: str, session_id: str) -> Tuple[
        ConversationSummaryBufferMemory, Optional[SessionContext]]:
        """
        Build and initialize memory for a conversation session.
        
        Loads existing session context from storage, retrieves any prior rolling
        summary, and creates a LangChain ConversationSummaryBufferMemory instance
        configured with the session's history adapter.
        
        Args:
            business_id: Unique identifier for the business/tenant
            session_id: Unique identifier for the conversation session
            
        Returns:
            Tuple containing:
                - ConversationSummaryBufferMemory: Configured LangChain memory instance
                - Optional[SessionContext]: Existing session context if found, None otherwise
        """
        context = self.store.load_context(business_id, session_id)
        prior_summary = (context.meta or {}).get("rolling_summary", "") if context and context.meta else ""
        history_adapter = LCMessageHistoryAdapter(store=self.store, business_id=business_id, session_id=session_id)
        memory = ConversationSummaryBufferMemory(
            llm=self.language_model,
            chat_memory=history_adapter,
            return_messages=True,
            max_token_limit=self.max_token_limit,
            moving_summary_buffer=prior_summary
        )
        return memory, context

    @staticmethod
    def history(memory: ConversationSummaryBufferMemory) -> List[BaseMessage]:
        """
        Extract conversation history from LangChain memory.
        
        Args:
            memory: LangChain ConversationSummaryBufferMemory instance
            
        Returns:
            List of BaseMessage objects representing the conversation history
        """
        return memory.load_memory_variables({}).get("history", [])

    def after_turn(
            self,
            memory: ConversationSummaryBufferMemory,
            *,
            business_id: str,
            session_id: str,
            user_text: str,
            ai_text: str,
            context: Optional[SessionContext] = None,
    ) -> None:
        """
        Process and persist memory after a conversation turn.
        
        This method handles the complete post-turn memory lifecycle:
        1. Saves the user/AI exchange to memory via LangChain adapter
        2. Reloads fresh context to avoid stale data conflicts
        3. Updates rolling summary with the current turn
        4. Checks if rollup is needed based on turn count
        5. If rollup triggered, summarizes older messages and trims history
        6. Persists updated metadata (summary and turn count) to storage
        
        The rollup process occurs every N turns (configured via rollup_every_n_turns)
        and keeps only the most recent messages (configured via keep_last_messages)
        while incorporating older messages into the rolling summary.
        
        Args:
            memory: LangChain memory instance for the session
            business_id: Unique identifier for the business/tenant
            session_id: Unique identifier for the conversation session
            user_text: User's message in this turn
            ai_text: AI's response in this turn
            context: Optional existing session context (unused, kept for compatibility)
        """
        # Let LangChain memory handle the write through our adapter
        # This ensures consistency with LangChain's internal state management
        memory.save_context({"input": user_text}, {"output": ai_text})

        # Reload to get the freshest state including the messages we just saved
        # This prevents race conditions where concurrent requests might have updated the history
        latest_context = self.store.load_context(business_id, session_id) or SessionContext(business_id=business_id, session_id=session_id, history=[], meta={})
        latest_context.meta = dict(latest_context.meta or {})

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

        # Check if we've hit the rollup threshold to prevent unbounded history growth
        # Using a deterministic turn count ensures predictable behavior across instances
        turn_count = int(latest_context.meta.get("turn_count", 0)) + 1
        is_rolled_up = False
        rolled_summary: Optional[str] = None

        if turn_count >= self.rollup_every_n_turns:
            # Convert to LangChain format for summarization
            langchain_messages: List[BaseMessage] = [self._to_langchain_message(message) for message in (latest_context.history or [])]
            cutoff_index = max(0, len(langchain_messages) - self.keep_last_messages)
            older_messages = langchain_messages[:cutoff_index]

            if older_messages:
                # Summarize the older messages into the rolling summary to compress context
                # This allows us to maintain long-term context without keeping full message history
                temporary_rollup_memory = ConversationSummaryBufferMemory(llm=self.language_model, return_messages=True)
                rolled_summary = temporary_rollup_memory.predict_new_summary(older_messages, updated_summary)
                is_rolled_up = True

            # Reset the turn counter to start the next rollup cycle
            turn_count = 0

        # Persist only the metadata changes to avoid expensive full history rewrites
        # The history itself was already saved via the LangChain adapter
        meta_patch = {"turn_count": turn_count}
        if is_rolled_up and rolled_summary is not None:
            meta_patch["rolling_summary"] = str(rolled_summary)
        else:
            meta_patch["rolling_summary"] = str(updated_summary)
        self.store.update_meta(business_id, session_id, meta_patch)

        # Trim the history in storage to match our keep_last_messages policy
        # This is done separately to avoid loading and re-saving the entire history
        if is_rolled_up:
            self.store.trim_history_keep_last(business_id, session_id, self.keep_last_messages)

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
