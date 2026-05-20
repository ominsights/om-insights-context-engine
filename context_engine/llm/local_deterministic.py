"""Deterministic local LLM for development and integration harnesses.

This is intentionally small and provider-shaped. It gives local runs a real
LangChain-compatible object without requiring a vendor API key, while keeping
production providers explicit in the DI factory.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Iterable, Sequence

from context_engine.scope import has_explicit_document_intent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field


class LocalDeterministicChatModel(BaseChatModel):
	"""Tiny deterministic chat model used only when ``LLM_PROVIDER=local``."""

	role: str="synthesis"
	label: str="local-deterministic"
	bound_kwargs: dict[str, Any]=Field(default_factory=dict)

	def bind(self, **kwargs: Any) -> "LocalDeterministicChatModel":
		merged=dict(self.bound_kwargs)
		merged.update(kwargs)
		return LocalDeterministicChatModel(role=self.role, label=self.label, bound_kwargs=merged)

	def bind_tools(self, tools: Sequence[Any]) -> "_LocalToolBoundChatModel":
		return _LocalToolBoundChatModel(self, tools)

	def invoke(self, messages: Sequence[BaseMessage], config: Any = None, **_: Any) -> AIMessage:
		response=self._response_text(messages)
		return AIMessage(content=response, usage_metadata=self._usage(messages, response))

	async def ainvoke(self, messages: Sequence[BaseMessage], config: Any = None, **kwargs: Any) -> AIMessage:
		return await asyncio.to_thread(self.invoke, messages, config=config, **kwargs)

	def _generate(
		self,
		messages: list[BaseMessage],
		stop: list[str] | None = None,
		run_manager: Any = None,
		**kwargs: Any,
	) -> ChatResult:
		message=self.invoke(messages, **kwargs)
		return ChatResult(generations=[ChatGeneration(message=message)])

	@property
	def _llm_type(self) -> str:
		return "local-deterministic"

	def get_num_tokens_from_messages(self, messages: Sequence[BaseMessage]) -> int:
		return sum(self.get_num_tokens(getattr(message, "content", "") or "") for message in messages or [])

	def get_num_tokens(self, text: str) -> int:
		return max(1, len(str(text).split()))

	def _response_text(self, messages: Sequence[BaseMessage]) -> str:
		query=_latest_human_text(messages)
		tool_text=_tool_text(messages)
		query_lower=query.lower()
		if _expects_context_refinement_json(messages):
			return json.dumps({
				"effective_query": query.replace("Refine this query:", "").strip() or query,
				"confidence": 0.0,
				"intent": "unknown",
				"candidate_kb_needed": False,
				"layout_hint": "standard",
				"reason": "local deterministic fallback kept the original query",
			})
		if tool_text:
			return (
				"Based on the retrieved uploaded evidence, I found relevant source material for this request. "
				"Please review the cited sources for the exact details."
			)
		if has_explicit_document_intent(query_lower):
			return (
				"I could not find usable uploaded-document evidence in this turn. "
				"Please attach or select the relevant document, then ask again."
			)
		return (
			"I can help analyze uploaded documents, answer workspace questions, draft professional text, "
			"and summarize retrieved evidence. For document-specific answers, I rely on uploaded sources."
		)

	def _usage(self, messages: Sequence[BaseMessage], response: str) -> dict[str, int]:
		input_tokens=self.get_num_tokens_from_messages(messages)
		output_tokens=self.get_num_tokens(response)
		return {"input_tokens": input_tokens, "output_tokens": output_tokens, "total_tokens": input_tokens + output_tokens}


class _LocalToolBoundChatModel:
	def __init__(self, model: LocalDeterministicChatModel, tools: Sequence[Any]) -> None:
		self.model=model
		self.tools=list(tools or [])

	async def ainvoke(self, messages: Sequence[BaseMessage], config: Any = None, **_: Any) -> AIMessage:
		query=_latest_human_text(messages)
		query_lower=query.lower()
		selected=self._select_tool(query_lower, messages)
		if not selected:
			return AIMessage(content="No tool selected.", tool_calls=[], usage_metadata=self.model._usage(messages, ""))
		args={"query": query}
		return AIMessage(
			content="",
			tool_calls=[{"name": selected, "args": args, "id": f"local_call_{selected}", "type": "tool_call"}],
			usage_metadata=self.model._usage(messages, ""),
		)

	def _select_tool(self, query_lower: str, messages: Sequence[BaseMessage]) -> str | None:
		if _is_generic_help_query(query_lower):
			return None
		if has_explicit_document_intent(query_lower) or _has_trusted_evidence_scope_hint(messages):
			tool = _first_evidence_provider_tool(self.tools)
			return getattr(tool, "name", None) if tool else None
		return None


def _latest_human_text(messages: Sequence[BaseMessage]) -> str:
	for message in reversed(messages or []):
		if isinstance(message, HumanMessage):
			return _string_content(message.content)
	return ""


def _tool_text(messages: Sequence[BaseMessage]) -> str:
	parts=[]
	for message in messages or []:
		if isinstance(message, ToolMessage):
			parts.append(_string_content(message.content))
	return "\n".join(parts)


def _string_content(content: Any) -> str:
	if isinstance(content, str):
		return content
	if isinstance(content, Iterable):
		try:
			return " ".join(str(item) for item in content)
		except TypeError:
			pass
	return str(content or "")


def _expects_context_refinement_json(messages: Sequence[BaseMessage]) -> bool:
	text="\n".join(_string_content(getattr(message, "content", "")) for message in messages or [])
	return (
		"Return valid JSON only" in text
		and '"effective_query"' in text
		and '"confidence"' in text
		and '"layout_hint"' in text
	)


def _compact(text: str, limit: int) -> str:
	text=" ".join((text or "").split())
	return text[:limit]


def _is_generic_help_query(query_lower: str) -> bool:
	normalized=" ".join((query_lower or "").strip().strip("?!.").split())
	return normalized in {
		"help",
		"hello",
		"hi",
		"hey",
		"hello what can you do",
		"what can you do",
		"how can you help",
		"show me what you can do",
	}


def _has_trusted_evidence_scope_hint(messages: Sequence[BaseMessage]) -> bool:
	text="\n".join(_string_content(getattr(message, "content", "")) for message in messages or [])
	return "Trusted evidence scope present:" in text


def _first_evidence_provider_tool(tools: Sequence[Any]) -> Any | None:
	for tool in tools or []:
		metadata = _tool_metadata(tool)
		if _tool_category(metadata) in {"retrieval", "search", "lookup"}:
			return tool
		if "evidence_chunks" in _metadata_list(metadata.get("provides")):
			return tool
		if str(metadata.get("contract_role") or "").lower() in {"evidence_provider", "evidence-producer", "producer"}:
			return tool
	return None


def _tool_metadata(tool: Any) -> dict[str, Any]:
	metadata=getattr(tool, "metadata", None) or {}
	if not isinstance(metadata, dict):
		return {}
	return metadata.get("mcp_tool", metadata) if isinstance(metadata.get("mcp_tool", metadata), dict) else {}


def _tool_category(metadata: dict[str, Any]) -> str:
	return str(metadata.get("category") or "").lower()


def _metadata_list(value: Any) -> list[str]:
	if value is None:
		return []
	if isinstance(value, str):
		return [value]
	if isinstance(value, Iterable):
		try:
			return [str(item) for item in value if item]
		except TypeError:
			return []
	return []
