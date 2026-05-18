"""Message conversion helpers for post-turn persistence."""

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from context_engine.models.session import ChatMessage as CEChatMessage


def to_langchain_message(message: CEChatMessage) -> BaseMessage:
	"""Convert a Context Engine chat message to a LangChain message."""
	role=(message.role or "").lower()
	additional_kwargs={"ce_meta": dict(message.meta or {})} if (message.meta or {}) else {}
	if role in ("human", "user"):
		return HumanMessage(content=message.content or "", additional_kwargs=additional_kwargs)
	if role in ("ai", "assistant"):
		return AIMessage(content=message.content or "", additional_kwargs=additional_kwargs)
	if role=="system":
		return SystemMessage(content=message.content or "", additional_kwargs=additional_kwargs)
	return AIMessage(content=message.content or "", additional_kwargs=additional_kwargs)


def to_context_engine_message(message: BaseMessage) -> CEChatMessage:
	"""Convert a LangChain message to a Context Engine chat message."""
	meta=dict(getattr(message, "additional_kwargs", {}) or {}).get("ce_meta") or {}
	if isinstance(message, HumanMessage):
		return CEChatMessage(role="human", content=message.content or "", meta=meta)
	if isinstance(message, AIMessage):
		return CEChatMessage(role="ai", content=message.content or "", meta=meta)
	if isinstance(message, SystemMessage):
		return CEChatMessage(role="system", content=message.content or "", meta=meta)
	return CEChatMessage(role="ai", content=getattr(message, "content", "") or "", meta=meta)
