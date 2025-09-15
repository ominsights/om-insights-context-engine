from typing import List
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage

from context_engine.memory.session_memory.session_memory_store import SessionMemoryStore
from context_engine.models.session import SessionContext, ChatMessage as CEChatMessage, Role


class LCMessageHistoryAdapter(BaseChatMessageHistory):
    def __init__(self, store: SessionMemoryStore, *, business_id: str, session_id: str):
        self.store = store
        self.business_id = business_id
        self.session_id = session_id

    @property
    def messages(self) -> List[BaseMessage]:
        ctx = self._load_or_empty()
        return [self._to_lc(m) for m in ctx.history]

    def add_user_message(self, content: str) -> None:
        ctx = self._load_or_empty()
        ctx.history.append(CEChatMessage(role=Role.USER, content=content, meta={}))
        self.store.save_context(ctx)

    def add_ai_message(self, content: str) -> None:
        ctx = self._load_or_empty()
        ctx.history.append(CEChatMessage(role=Role.ASSISTANT, content=content, meta={}))
        self.store.save_context(ctx)

    def clear(self) -> None:
        self.store.clear_context(self.business_id, self.session_id)

    # ---- helpers ----
    def _load_or_empty(self) -> SessionContext:
        ctx = self.store.load_context(self.business_id, self.session_id)
        if ctx is None:
            ctx = SessionContext(business_id=self.business_id, session_id=self.session_id, history=[])
        return ctx

    @staticmethod
    def _to_lc(msg: CEChatMessage) -> BaseMessage:
        role = (msg.role or "").lower()
        content = msg.content or ""
        if role in ("human", "user"):
            return HumanMessage(content=content)
        if role in ("ai", "assistant"):
            return AIMessage(content=content)
        if role == "system":
            return SystemMessage(content=content)
        return AIMessage(content=content)

    # NEW: efficient batch add (called by ConversationSummaryBufferMemory)
    def add_messages(self, messages: List[BaseMessage]) -> None:
        ctx = self._load_or_empty()
        for m in messages:
            if isinstance(m, HumanMessage):
                ctx.history.append(CEChatMessage(role="human", content=m.content or "", meta={}))
            elif isinstance(m, AIMessage):
                ctx.history.append(CEChatMessage(role="ai", content=m.content or "", meta={}))
            elif isinstance(m, SystemMessage):
                ctx.history.append(CEChatMessage(role="system", content=m.content or "", meta={}))
            else:
                ctx.history.append(CEChatMessage(role="ai", content=getattr(m, "content", "") or "", meta={}))
        self.store.save_context(ctx)

    def add_message(self, message: BaseMessage) -> None:
        self.add_messages([message])