from typing import Tuple, Optional, List, Any
from langchain.memory import ConversationSummaryBufferMemory
from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage

from context_engine.memory.langchain_history_adapter import LCMessageHistoryAdapter
from context_engine.memory.session_memory.session_memory_store import SessionMemoryStore
from context_engine.models.session import SessionContext, ChatMessage as CEChatMessage


class MemoryCoordinator:
    """
    Owns LC memory + persistence of rolling_summary,
    and performs a fixed-interval rollup (every `rollup_every_n_turns`) to compact history.
    	✅ Cross-turn persistence using your store (not LC’s in-process memory).
	•	✅ Rolling summary in ctx.meta (portable across instances).
	•	✅ Deterministic pruning (every N turns), not just token thresholds.
	•	✅ Fresh reload before writes (no stale history stomping).
	•	✅ Schema adapters to keep app types and LC types clean.
    """

    def __init__(
        self,
        store: SessionMemoryStore,
        llm: BaseLanguageModel,
        *,
        max_token_limit: int = 1600,
        rollup_every_n_turns: int = 10,   # <-- summarize every 10 turns
        keep_last_messages: int = 4,      # keep last 2 user+ai pairs
    ):
        self.store = store
        self.llm = llm
        self.max_token_limit = max_token_limit
        self.rollup_every_n_turns = rollup_every_n_turns
        self.keep_last_messages = keep_last_messages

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
        # 1) Let LC memory write user/ai messages via adapter -> store
        memory.save_context({"input": user_text}, {"output": ai_text})

        # 2) Reload fresh context to avoid overwriting newly stored history
        latest_ctx = self.store.load_context(business_id, session_id) or SessionContext(business_id=business_id, session_id=session_id, history=[], meta={})
        latest_ctx.meta = dict(latest_ctx.meta or {})

        # 3) Persist LC's running summary string (if any) into meta
        updated_summary: Any = getattr(memory, "moving_summary_buffer", None)
        if updated_summary is None:
            updated_summary = getattr(memory, "buffer", None)
        if updated_summary:
            if isinstance(updated_summary, list):  # defensive
                updated_summary = "\n".join(getattr(m, "content", str(m)) for m in updated_summary)
            latest_ctx.meta["rolling_summary"] = str(updated_summary)

        # 4) Turn counter & deterministic rollup
        turn_count = int(latest_ctx.meta.get("turn_count", 0)) + 1
        latest_ctx.meta["turn_count"] = turn_count

        if turn_count >= self.rollup_every_n_turns:
            self._rollup_summary_and_trim(latest_ctx)
            latest_ctx.meta["turn_count"] = 0  # reset the cadence

        # 5) Save context (history possibly trimmed; meta updated)
        self.store.save_context(latest_ctx)

    # ---- helpers ---------------------------------------------------------

    def _rollup_summary_and_trim(self, ctx: SessionContext) -> None:
        """Summarize all but the most-recent messages into rolling_summary and keep only a small tail."""
        if not ctx.history:
            return

        # Convert CE -> LC
        lc_msgs: List[BaseMessage] = [self._to_lc(m) for m in ctx.history]

        # Split into older (to summarize) and recent tail (to keep)
        cutoff = max(0, len(lc_msgs) - self.keep_last_messages)
        older_msgs = lc_msgs[:cutoff]
        recent_tail = lc_msgs[cutoff:] if cutoff > 0 else lc_msgs

        if older_msgs:
            # Use LC's summary helper with the same LLM
            tmp = ConversationSummaryBufferMemory(llm=self.llm, return_messages=True)
            prior = (ctx.meta or {}).get("rolling_summary", "") or ""
            new_summary = tmp.predict_new_summary(older_msgs, prior)

            # Persist summary as text
            ctx.meta = dict(ctx.meta or {})
            ctx.meta["rolling_summary"] = str(new_summary)

            # Trim history to just the recent tail (LC -> CE)
            ctx.history = [self._to_ce(m) for m in recent_tail]

    @staticmethod
    def _to_lc(msg: CEChatMessage) -> BaseMessage:
        role = (msg.role or "").lower()
        if role in ("human", "user"):
            return HumanMessage(content=msg.content or "")
        if role in ("ai", "assistant"):
            return AIMessage(content=msg.content or "")
        if role == "system":
            return SystemMessage(content=msg.content or "")
        return AIMessage(content=msg.content or "")

    @staticmethod
    def _to_ce(msg: BaseMessage) -> CEChatMessage:
        if isinstance(msg, HumanMessage):
            return CEChatMessage(role="human", content=msg.content or "", meta={})
        if isinstance(msg, AIMessage):
            return CEChatMessage(role="ai", content=msg.content or "", meta={})
        if isinstance(msg, SystemMessage):
            return CEChatMessage(role="system", content=msg.content or "", meta={})
        return CEChatMessage(role="ai", content=getattr(msg, "content", "") or "", meta={})