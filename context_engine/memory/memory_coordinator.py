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
            moving_summary_buffer=prior_summary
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

        # 3) Deterministically update rolling summary with JUST this turn
        prior_summary = latest_ctx.meta.get("rolling_summary", "") or ""
        delta_msgs: List[BaseMessage] = []
        if user_text:
            delta_msgs.append(HumanMessage(content=user_text))
        if ai_text:
            delta_msgs.append(AIMessage(content=ai_text))
        updated_summary = prior_summary
        if delta_msgs:
            tmp = ConversationSummaryBufferMemory(llm=self.llm, return_messages=True)
            updated_summary = tmp.predict_new_summary(delta_msgs, prior_summary)

        # 4) Turn counter & deterministic rollup
        turn_count = int(latest_ctx.meta.get("turn_count", 0)) + 1
        rolled = False
        rolled_summary: Optional[str] = None

        if turn_count >= self.rollup_every_n_turns:
            # Build rollup over "older" span (all but the recent tail)
            lc_msgs: List[BaseMessage] = [self._to_lc(m) for m in (latest_ctx.history or [])]
            cutoff = max(0, len(lc_msgs) - self.keep_last_messages)
            older_msgs = lc_msgs[:cutoff]

            if older_msgs:
                tmp2 = ConversationSummaryBufferMemory(llm=self.llm, return_messages=True)
                # roll older span into the most up-to-date summary (includes this turn)
                rolled_summary = tmp2.predict_new_summary(older_msgs, updated_summary)
                rolled = True

            # reset cadence
            turn_count = 0

        # 5) Persist meta-only changes
        meta_patch = {"turn_count": turn_count}
        if rolled and rolled_summary is not None:
            meta_patch["rolling_summary"] = str(rolled_summary)
        else:
            meta_patch["rolling_summary"] = str(updated_summary)
        self.store.update_meta(business_id, session_id, meta_patch)

        # 6) If we rolled up, trim history tail in-place (no full re-save)
        if rolled:
            self.store.trim_history_keep_last(business_id, session_id, self.keep_last_messages)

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