# context_engine/adapters/mcp_server/tool_selector.py
"""
LLM-based Tool Selector — data-driven, vertical-agnostic.

The selection prompt teaches the LLM HOW to select tools.
Tool-specific routing comes from tool metadata (description, selection_hint,
usage_examples) loaded from the MCP server via bind_tools().

No tool names or domain logic hardcoded. Adding a new tool = adding it
to the MCP server's tool registry. Zero code changes here.
"""
import asyncio
from typing import Any, Dict, List, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from langchain_core.tools import BaseTool

from context_engine.adapters.mcp_server.protocols import ToolSelector
from context_engine.observability.safe_payloads import query_log_meta, text_log_meta
from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("mcp-client")

TOOL_SELECTION_TIMEOUT=30.0

_SYSTEM_PROMPT=("You are a tool selection assistant for a professional intelligence platform. "
					"Professionals upload their own documents and use AI tools to analyze them.\n\n"
					"Your ONLY job is to select which tools to call based on the user's query "
					"and the available tools. Each tool has a description, usage guidance, "
					"and example queries — use these to make your decision.\n\n"
					"SELECTION STRATEGY:\n"
					"1. Read the user's query carefully\n"
					"2. Review each available tool's description and 'When to use' guidance\n"
					"3. Pick the tool whose description best matches the user's intent\n"
					"4. Use document-retrieval tools only when the user clearly asks about scoped/uploaded documents "
					"or the request already includes explicit document/project scope\n\n"
					"RULES:\n"
					"- It is valid to call no tools when the query can be answered by general reasoning.\n"
					"- NEVER call the same tool twice with the same arguments.\n"
					"- If a tool requires scoped evidence and no scope is present, do not invent scope.\n"
					"- Context hints and preferred categories are advisory; tool metadata is the source of truth.\n"
					"- When explicit document/project scope is present and the query asks about the selected professional records, "
					"prefer the most specific scoped-document tool whose metadata matches the request.\n"
					"- For questions about an earlier session or prior discussion, call no document-evidence tool "
					"unless the current request also includes explicit document/project scope.\n"
					"- When a selected tool says it requires evidence, select that tool for the user's intent; "
					"the evidence planner may materialize its required evidence before execution.\n"
					"- Fill arguments only from the query, conversation context, or schema defaults. "
					"Omit optional arguments when you are unsure.\n"
					"- For follow-up questions ('tell me more', 'explain that'), use conversation "
					"history only when the current query clearly refers to the prior answer.\n")


class LLMToolSelector(ToolSelector):
	"""Data-driven tool selector — vertical-agnostic."""
	
	def __init__(self, language_model: BaseChatModel, max_history_messages: int = 6,
				 include_summary: bool = True) -> None:
		self.language_model=language_model
		self.max_history_messages=max_history_messages
		self.include_summary=include_summary
	
	@staticmethod
	def _merge_metadata(config: Optional[Dict[str, Any]], **ids: Any) -> Dict[str, Any]:
		cfg=dict(config or {})
		md=dict(cfg.get("metadata") or {})
		md.update({k: v for k, v in ids.items() if v})
		cfg["metadata"]=md
		return cfg
	
	def _build_messages(self, user_query: str, conversation_history: Optional[List[BaseMessage]] = None,
						conversation_summary: Optional[str] = None, business_id: Optional[str] = None,
						domain: str = "all", document_filenames: Optional[List[str]] = None,
						tool_selection_hint: Optional[Dict[str, Any]] = None) -> List[BaseMessage]:
		"""Build message sequence for tool selection LLM call."""
		messages=[]
		system_content=_SYSTEM_PROMPT
		context_parts=[]
		if business_id:
			context_parts.append(f"Business: {business_id}")
		if domain and domain!="all":
			context_parts.append(f"Domain: {domain}")
		if document_filenames:
			doc_list=", ".join(document_filenames[:15])
			context_parts.append(f"Explicitly scoped documents: {doc_list}")
		if tool_selection_hint:
			query_type=tool_selection_hint.get("query_type")
			layout_hint=tool_selection_hint.get("layout_hint")
			preferred_categories=tool_selection_hint.get("preferred_categories") or []
			evidence_scope=tool_selection_hint.get("evidence_scope") or {}
			if query_type:
				context_parts.append(f"Detected query type: {query_type}")
			if layout_hint:
				context_parts.append(f"Context layout hint: {layout_hint}")
			if tool_selection_hint.get("needs_cross_session"):
				context_parts.append("Previous-session context is needed for this query")
			if preferred_categories:
				context_parts.append("Preferred generic tool categories: " + ", ".join(preferred_categories))
			if evidence_scope.get("has_scope"):
				scope_fields=", ".join(evidence_scope.get("scope_fields") or [])
				document_count=evidence_scope.get("document_count", 0)
				project_scope=bool(evidence_scope.get("has_project_scope"))
				context_parts.append(
					f"Trusted evidence scope present: fields={scope_fields}; "
					f"document_count={document_count}; project_scope={project_scope}"
				)
		if context_parts:
			system_content+="\nCONTEXT:\n" + "\n".join(f"- {p}" for p in context_parts)
		messages.append(SystemMessage(content=system_content))
		if self.include_summary and conversation_summary:
			messages.append(SystemMessage(content=f"Conversation Summary: {conversation_summary}"))
		if conversation_history:
			valid=[m for m in conversation_history if m is not None and isinstance(m, BaseMessage)]
			if valid and self.max_history_messages:
				messages.extend(valid[-self.max_history_messages:])
		messages.append(HumanMessage(content=user_query))
		return messages
	
	async def select_tool(self, user_query: str, tools: List[BaseTool], **kwargs) -> Dict[str, Any]:
		"""Select tools based on query, tool descriptions, and conversation context."""
		config=kwargs.pop("config", None)
		conversation_history=kwargs.pop("conversation_history", None)
		conversation_summary=kwargs.pop("conversation_summary", None)
		request_id=kwargs.pop("request_id", None)
		business_id=kwargs.pop("business_id", None)
		session_id=kwargs.pop("session_id", None)
		conversation_id=kwargs.pop("conversation_id", None)
		domain=kwargs.pop("domain", "all")
		document_filenames=kwargs.pop("document_filenames", [])
		tool_selection_hint=kwargs.pop("tool_selection_hint", None)

		# Propagate trace_id from LogContext so MCP server logs correlate with CE logs
		from shared_layer.logging import LogContext as _LogContext
		trace_id=_LogContext.get_dict().get("trace_id")

		merged_config=self._merge_metadata(config, request_id=request_id, business_id=business_id,
										   session_id=session_id, conversation_id=conversation_id,
										   trace_id=trace_id, )
		logger.info("Tool selection starting",
					extra={**query_log_meta(user_query), "available_tools": [t.name for t in tools], "tool_count": len(tools),
						   "has_history": bool(conversation_history), "has_summary": bool(conversation_summary),
						   "business_id": business_id})
		language_model_with_tools=self.language_model.bind_tools(tools)
		try:
			messages=self._build_messages(user_query, conversation_history, conversation_summary,
										  business_id=business_id, domain=domain,
										  document_filenames=document_filenames,
										  tool_selection_hint=tool_selection_hint, )
			tool_call_info: BaseMessage=await asyncio.wait_for(
				language_model_with_tools.ainvoke(messages, config=merged_config), timeout=TOOL_SELECTION_TIMEOUT, )
			tool_calls=getattr(tool_call_info, "tool_calls", []) or []
			logger.info("Tool selection completed", extra={**query_log_meta(user_query),
														   "selected_tools": [tc.get("name") for tc in
																			  tool_calls] if tool_calls else [],
														   "tool_call_count": len(tool_calls),
														   **text_log_meta("response_content", getattr(tool_call_info, "content", ""))})
			return {"selection_message": tool_call_info, "tool_calls": tool_calls}
		except asyncio.TimeoutError:
			logger.error(f"Tool selection timed out after {TOOL_SELECTION_TIMEOUT}s",
						 extra={**query_log_meta(user_query), "business_id": business_id})
			return {"selection_message": None, "tool_calls": [],
					"debug_error": f"Tool selection timed out after {TOOL_SELECTION_TIMEOUT}s"}
		except Exception as error:
			logger.error(f"Tool selection failed: {error}",
						 extra={**query_log_meta(user_query), "error_type": type(error).__name__})
			return {"selection_message": None, "tool_calls": [], "debug_error": f"{type(error).__name__}: {error}"}
