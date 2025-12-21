from typing import List, Optional
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage

from context_engine.memory.session_memory.session_memory_store import SessionMemoryStore
from context_engine.models.session import SessionContext, ChatMessage as CEChatMessage


class LCMessageHistoryAdapter(BaseChatMessageHistory):
    """
    Adapter that bridges LangChain's chat history interface with our SessionMemoryStore.
    
    This adapter supports context pre-loading to avoid redundant store.load_context() calls.
    When initial_context is provided, it's cached and reused, significantly reducing
    storage I/O operations (especially important for Redis-backed stores).
    
    Performance optimization:
    - Without pre-loading: 3-4 load_context() calls per request
    - With pre-loading: 1 load_context() call per request
    """

    def __init__(self, store: SessionMemoryStore, *, business_id: str, session_id: str,
            initial_context: Optional[SessionContext] = None) -> None:
        """
        Initialize the LangChain message history adapter.
        
        Args:
            store: Session memory store for persistence
            business_id: Unique identifier for the business/tenant
            session_id: Unique identifier for the conversation session
            initial_context: Optional pre-loaded context to avoid redundant loads.
                           If provided, this context is cached and reused for the
                           adapter's lifetime, avoiding multiple store.load_context() calls.
        """
        self.store = store
        self.business_id = business_id
        self.session_id = session_id
        # Cache the initial context to avoid redundant loads
        # This is especially important when the context was already loaded
        # during memory coordinator's build phase
        self._cached_context = initial_context

    @property
    def messages(self) -> List[BaseMessage]:
        """
        Get conversation messages in LangChain format.
        
        Uses cached context if available, otherwise loads from store.
        This property is called frequently by LangChain, so caching
        provides significant performance benefits.
        """
        context = self._load_or_empty()
        return [self._to_langchain_message(message) for message in context.history]

    # ---- helper ----
    def _load_or_empty(self) -> SessionContext:
        """
        Load session context with caching optimization.
        
        Returns cached context if available, otherwise loads from store
        and caches the result. This prevents redundant load_context() calls
        within the same request lifecycle.
        
        Returns:
            SessionContext: The session context (cached or freshly loaded)
        """
        # Return cached context if available
        if self._cached_context is not None:
            return self._cached_context

        # Load from store and cache it
        context = self.store.load_context(self.business_id, self.session_id)
        if context is None:
            context = SessionContext(business_id=self.business_id, session_id=self.session_id, history=[])

        # Cache for subsequent calls
        self._cached_context = context
        return context

    def _invalidate_cache(self) -> None:
        """
        Invalidate the cached context.
        
        Called after mutations (add_messages, clear) to ensure subsequent
        reads get fresh data from the store.
        """
        self._cached_context = None

    @staticmethod
    def _to_langchain_message(message: CEChatMessage) -> BaseMessage:
        role = (message.role or "").lower()
        content = message.content or ""
        if role in ("human", "user"):
            return HumanMessage(content=content)
        if role in ("ai", "assistant"):
            return AIMessage(content=content)
        if role == "system":
            return SystemMessage(content=content)
        return AIMessage(content=content)

    # Efficient batch add (called by ConversationSummaryBufferMemory)
    def add_messages(self, messages: List[BaseMessage]) -> None:
        """
        Add multiple messages to the conversation history.
        
        This method loads the current context (using cache if available),
        appends the new messages, saves to store, and invalidates the cache
        to ensure subsequent reads get fresh data.
        
        Args:
            messages: List of LangChain messages to add
        """
        context = self._load_or_empty()
        for message in messages:
            if isinstance(message, HumanMessage):
                context.history.append(CEChatMessage(role="human", content=message.content or "", meta={}))
            elif isinstance(message, AIMessage):
                context.history.append(CEChatMessage(role="ai", content=message.content or "", meta={}))
            elif isinstance(message, SystemMessage):
                context.history.append(CEChatMessage(role="system", content=message.content or "", meta={}))
            else:
                context.history.append(CEChatMessage(role="ai", content=getattr(message, "content", "") or "", meta={}))

        self.store.save_context(context)

        # Invalidate cache after mutation to ensure fresh reads
        # This is important for subsequent operations in the same request
        self._invalidate_cache()

    def add_message(self, message: BaseMessage) -> None:
        """Add a single message to the conversation history."""
        self.add_messages([message])

    def clear(self) -> None:
        """
        Clear all messages from the conversation history.
        
        Invalidates cache after clearing to ensure subsequent reads
        reflect the empty state.
        """
        self.store.clear_context(self.business_id, self.session_id)
        # Invalidate cache after clearing
        self._invalidate_cache()
