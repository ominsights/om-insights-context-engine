# context_engine/memory/session_memory/langchain_session_memory.py
from __future__ import annotations
from typing import Any, Dict, List
from pydantic import PrivateAttr, ConfigDict

from langchain.memory.chat_memory import BaseChatMemory
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage, BaseMessage

from context_engine.models.session import SessionContext, ChatMessage as CEChatMessage, Role
from context_engine.memory.session_memory.session_memory_store import SessionMemoryStore
from context_engine.memory.session_memory.inmemory_session_memory_store import InMemorySessionMemoryStore
from langchain_core.messages import SystemMessage

_SUMMARY_KEY = "rolling_summary"

class LCSessionMemory(BaseChatMemory):
    """LangChain-compatible wrapper around OmniInsights' SessionMemoryStore.
    - Persists short-term chat history in your existing store (process-local or Redis).
    - Safe for multi-instance deployments because the *store* owns persistence(local buffer store or redis store).
    - Honors TTL and max_messages enforced by the underlying store."""

    # allow arbitrary types in private attrs
    model_config = ConfigDict(arbitrary_types_allowed=True)
    # --- Private attributes Pydantic won't try to validate/serialize ---
    _store: SessionMemoryStore = PrivateAttr()
    _business_id: str = PrivateAttr()
    _session_id: str = PrivateAttr()
    _memory_key: str = PrivateAttr(default="chat_history")
    _input_key: str = PrivateAttr(default="input")
    _output_key: str = PrivateAttr(default="output")

    def __init__(
        self,
        *,
        store: SessionMemoryStore,
        business_id: str,
        session_id: str,
        memory_key: str = "chat_history",
        input_key: str = "input",
        output_key: str = "output",
        return_messages: bool = True,
    ):
        super().__init__(return_messages=return_messages)

        if not isinstance(store, SessionMemoryStore):
            raise TypeError(f"Expected SessionMemoryStore instance, got {type(store).__name__}")

        # set private attrs
        self._store = store
        self._business_id = business_id
        self._session_id = session_id
        self._memory_key = memory_key
        self._input_key = input_key
        self._output_key = output_key

    # Expose read-only properties (optional but convenient)
    @property
    def business_id(self) -> str: return self._business_id
    @property
    def session_id(self) -> str: return self._session_id
    @property
    def memory_key(self) -> str: return self._memory_key
    @property
    def input_key(self) -> str: return self._input_key
    @property
    def output_key(self) -> str: return self._output_key

    # ---- BaseChatMemory API ----
    @property
    def memory_variables(self) -> List[str]:
        # The variable name that will be injected into the prompt/chain.
        return [self._memory_key]

    def load_memory_variables(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        ctx = self._load_or_empty()
        sys = self._summary_system_message(ctx)
        lc_messages = ([sys] if sys else []) + [self._to_lc(m) for m in ctx.history]
        return {self._memory_key: lc_messages} if self.return_messages else \
            {self._memory_key: "\n".join(self._format_for_text(m) for m in ctx.history)}

    def save_context(self, inputs: Dict[str, Any], outputs: Dict[str, Any]) -> None:
        """
        Append the latest human/AI turn to the store.
        - Extracts `input_key` from `inputs`
        - Extracts `output_key` from `outputs`
        """
        user_text = _safe_str(inputs.get(self._input_key, ""))
        ai_text = _safe_str(outputs.get(self._output_key, ""))

        ctx = self._load_or_empty()
        if user_text:
            ctx.history.append(CEChatMessage(role= Role.ASSISTANT, content=user_text, meta={}))
        if ai_text:
            ctx.history.append(CEChatMessage(role = Role.USER, content=ai_text, meta={}))

        self._store.save_context(ctx)

    def clear(self) -> None:
        self._store.clear_context(self._business_id, self._session_id)

    # ---- Helpers ----
    def _load_or_empty(self) -> SessionContext:
        ctx = self._store.load_context(self._business_id, self._session_id)
        if ctx is None:
            ctx = SessionContext(business_id=self._business_id, session_id=self._session_id, history=[])
        return ctx

    def _summary_system_message(self, ctx: SessionContext):
        summary = (ctx.meta or {}).get(_SUMMARY_KEY)
        if summary:
            return SystemMessage(content=f"Conversation summary so far:\n{summary}")
        return None
    @staticmethod
    def _to_lc(msg: CEChatMessage) -> BaseMessage:
        """Convert OmniInsights ChatMessage -> LangChain BaseMessage."""
        role = (msg.role or "").lower()
        content = msg.content or ""

        if role in ("human", "user"):
            return HumanMessage(content=content)
        if role in ("ai", "assistant"):
            return AIMessage(content=content)

        if role == "system":
            return SystemMessage(content=content)

        if role == "tool":
            tool_call_id = (msg.meta or {}).get("tool_call_id") if isinstance(msg.meta, dict) else None
            if tool_call_id:
                return ToolMessage(content=content, tool_call_id=tool_call_id)

        # Default to AIMessage for unknown roles to avoid prompt crashes.
        return AIMessage(content=content)

    @staticmethod
    def _format_for_text(msg: CEChatMessage) -> str:
        """Plain-text render for return_messages=False mode."""
        role = (msg.role or "ai").upper()
        return f"{role}: {msg.content}"


# ---------------------- OPTIONAL: light convenience wrapper -----------------

def build_inmemory_lc_memory(
    *,
    business_id: str,
    session_id: str,
    ttl_seconds: int = 60 * 60,
    max_messages: int = 50,
    memory_key: str = "chat_history",
    input_key: str = "input",
    output_key: str = "output",
    return_messages: bool = True,
) -> LCSessionMemory:
    """
    Quick builder that mirrors your existing InMemorySessionMemoryStore defaults
    and returns a ready-to-use LangChain-compatible memory object.
    """
    store = InMemorySessionMemoryStore(ttl_seconds=ttl_seconds, max_messages=max_messages)
    return LCSessionMemory(
        store=store,
        business_id=business_id,
        session_id=session_id,
        memory_key=memory_key,
        input_key=input_key,
        output_key=output_key,
        return_messages=return_messages,
    )


def _safe_str(x: Any) -> str:
    return x if isinstance(x, str) else ("" if x is None else str(x))