from typing import Tuple, Optional, List, Any
from langchain.memory import ConversationSummaryBufferMemory
from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import BaseMessage

from context_engine.memory.langchain_history_adapter import LCMessageHistoryAdapter
from context_engine.memory.session_memory.session_memory_store import SessionMemoryStore
from context_engine.models.session import SessionContext


class MemoryCoordinator:
    """Owns LC memory creation + persistence of rolling_summary to store."""

    def __init__(self, store: SessionMemoryStore, llm: BaseLanguageModel, *, max_token_limit: int = 1600):
        self.store = store
        self.llm = llm
        self.max_token_limit = max_token_limit

    def build(self, *, business_id: str, session_id: str) -> Tuple[
        ConversationSummaryBufferMemory, Optional[SessionContext]]:
        ctx = self.store.load_context(business_id, session_id)
        prior_summary = (ctx.meta or {}).get("rolling_summary", "") if ctx and ctx.meta else ""
        history_adapter = LCMessageHistoryAdapter(store=self.store, business_id=business_id, session_id=session_id)
        memory = ConversationSummaryBufferMemory(
            llm=self.llm,
            chat_memory=history_adapter,
            return_messages=True,
            max_token_limit=self.max_token_limit,
        )
        return memory, ctx

    @staticmethod
    def history(memory: ConversationSummaryBufferMemory) -> List[BaseMessage]:
        return memory.load_memory_variables({}).get("history", [])

    def after_turn(
            self,
            memory: ConversationSummaryBufferMemory,
            *,
            business_id: str,
            session_id: str,
            user_text: str,
            ai_text: str,
            ctx: Optional[SessionContext] = None,
    ) -> None:
        # Let LC memory write the new user/ai messages via the adapter/store
        memory.save_context({"input": user_text}, {"output": ai_text})
        updated_summary = getattr(memory, "moving_summary_buffer", None) or getattr(memory, "buffer", None)
        if updated_summary:
            # ✅ Reload a FRESH context so we don't overwrite newly stored history
            latest_ctx = self.store.load_context(business_id, session_id)
            if latest_ctx is None:
                latest_ctx = SessionContext(
                    business_id=business_id,
                    session_id=session_id,
                    history=[],  # history will already be in store via adapter
                    meta={},
                )
            latest_ctx.meta = dict(latest_ctx.meta or {})
            latest_ctx.meta["rolling_summary"] = str(updated_summary)

            # Save meta alongside the current history snapshot
            self.store.save_context(latest_ctx)
