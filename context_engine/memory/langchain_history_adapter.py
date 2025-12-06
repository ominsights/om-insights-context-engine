from typing import List
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage

from context_engine.memory.session_memory.session_memory_store import SessionMemoryStore
from context_engine.models.session import SessionContext, ChatMessage as CEChatMessage


class LCMessageHistoryAdapter(BaseChatMessageHistory):
    def __init__(self, store: SessionMemoryStore, *, business_id: str, session_id: str) -> None:
        self.store = store
        self.business_id = business_id
        self.session_id = session_id

    @property
    def messages(self) -> List[BaseMessage]:
        context = self._load_or_empty()
        return [self._to_langchain_message(message) for message in context.history]

    # ---- helper ----
    def _load_or_empty(self) -> SessionContext:
        context = self.store.load_context(self.business_id, self.session_id)
        if context is None:
            context = SessionContext(business_id=self.business_id, session_id=self.session_id, history=[])
        return context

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

    #Efficient batch add (called by ConversationSummaryBufferMemory)
    def add_messages(self, messages: List[BaseMessage]) -> None:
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

    def add_message(self, message: BaseMessage) -> None:
        self.add_messages([message])

    def clear(self) -> None:
        self.store.clear_context(self.business_id, self.session_id)
