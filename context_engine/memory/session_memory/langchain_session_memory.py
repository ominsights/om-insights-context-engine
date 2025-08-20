# context_engine/memory/langchain_session_memory.py

from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple

from langchain.memory.chat_memory import BaseChatMemory
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage, BaseMessage

from context_engine.models.session import SessionContext, ChatMessage as CEChatMessage
from .inmemory_session_memory_store import InMemorySessionMemoryStore
from .session_memory_store import SessionMemoryStore


class LCSessionMemory(BaseChatMemory):
    """
    LangChain-compatible wrapper around OmniInsights' SessionMemoryStore.

    - Persists short-term chat history in your existing store (process-local or Redis).
    - Safe for multi-instance deployments because the *store* owns persistence(local buffer store or redis store).
    - Honors TTL and max_messages enforced by the underlying store.

    Usage:
        store = SessionMemoryStore(ttl_seconds=1800, max_messages=30)
        memory = LCSessionMemory(
            store=store,
            business_id="acme",
            session_id="sess-123",
            memory_key="chat_history",
            return_messages=True,   # recommended
        )
        # Plug `memory` into LangChain chains/agents.
    """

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
        self.store = store
        self.business_id = business_id
        self.session_id = session_id
        self.memory_key = memory_key
        self.input_key = input_key
        self.output_key = output_key

    # ---- Required BaseChatMemory API --------------------------------------

    @property
    def memory_variables(self) -> List[str]:
        # The variable name that will be injected into the prompt/chain.
        return [self.memory_key]

    def load_memory_variables(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Fetch the most recent window of messages from the store and return them
        in LangChain format. If return_messages=False, a single concatenated string
        will be returned instead (not recommended for complex prompts).
        """
        ctx = self._load_or_empty()

        lc_messages: List[BaseMessage] = [self._to_lc(m) for m in ctx.history]

        if self.return_messages:
            return {self.memory_key: lc_messages}
        else:
            # Simple text join fallback (kept for API completeness).
            text = "\n".join(self._format_for_text(m) for m in ctx.history)
            return {self.memory_key: text}

    def save_context(self, inputs: Dict[str, Any], outputs: Dict[str, Any]) -> None:
        """
        Append the latest human/AI turn to the store.
        - Extracts `input_key` from `inputs`
        - Extracts `output_key` from `outputs`
        """
        user_text = _safe_str(inputs.get(self.input_key, ""))
        ai_text = _safe_str(outputs.get(self.output_key, ""))

        # Load current window, append the two new messages, then persist back.
        ctx = self._load_or_empty()

        if user_text:
            ctx.history.append(
                CEChatMessage(role="human", content=user_text, meta={})
            )
        if ai_text:
            ctx.history.append(
                CEChatMessage(role="ai", content=ai_text, meta={})
            )

        self.store.save_context(ctx)

    def clear(self) -> None:
        """Clear this (business_id, session_id) context from the store."""
        self.store.clear_context(self.business_id, self.session_id)

    # ---- Helpers -----------------------------------------------------------

    def _load_or_empty(self) -> SessionContext:
        ctx = self.store.load_context(self.business_id, self.session_id)
        if ctx is None:
            ctx = SessionContext(
                business_id=self.business_id,
                session_id=self.session_id,
                history=[],
            )
            # No need to save immediately; we save on first append.
        return ctx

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
            # ToolMessage expects tool_call_id; store it in meta if available.
            tool_call_id = None
            if isinstance(msg.meta, dict):
                tool_call_id = msg.meta.get("tool_call_id")
            # Fallback to generic BaseMessage if no tool_call_id is present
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


# ---------------------- Notes on scale & persistence ------------------------
# - This file uses your *process-local* InMemorySessionMemoryStore.
#   For production, switch to a Redis-backed store that implements the same
#   (load_context / save_context / clear_context) interface and pass it into
#   LCSessionMemory(store=RedisSessionMemoryStore(...), ...).
#
# - TTL & max_messages are enforced by the store. LangChain only reads/writes.
#   That keeps containers stateless and prevents RAM bloat at scale.
# ---------------------------------------------------------------------------


# ---------------------- tiny util ------------------------------------------

def _safe_str(x: Any) -> str:
    if x is None:
        return ""
    return x if isinstance(x, str) else str(x)