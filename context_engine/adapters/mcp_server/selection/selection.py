"""Tool selection delegate for MCPServerToolStageAdapter."""

import asyncio
import re
import uuid
from typing import Optional

from context_engine.observability.safe_payloads import query_log_meta
from context_engine.adapters.mcp_server.delegates import ToolStageDelegate
from context_engine.scope import has_explicit_document_intent, trusted_document_filenames
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("mcp-client")


class ToolSelection(ToolStageDelegate):
	async def select_tool_calls(self, **kwargs) -> tuple:
		return await self._select_tool_calls(**kwargs)

	async def _select_tool_calls(self, *, query: str, tools: list, mcp_context, request, business_id: str,
								 domain: str, active_tools, deadline: float, context_strategy) -> tuple:
		"""Select tool calls through the correct request path."""
		query_lower = (query or "").strip().lower()
		generic_help_query = not active_tools and self._is_capability_help_query(query_lower)
		if generic_help_query:
			logger.info("Skipping tool selection for generic help query",
						extra={"business_id": business_id, **query_log_meta(query)})
			return None, [], True, [
				self._stage_warning("CAPABILITY_HELP_NO_TOOLS",
					"Skipped tool selection for a generic capability-help query", "tool_selection", "info")
			]
		query_type = getattr(context_strategy, "query_type", None) if context_strategy else None
		if not active_tools and query_type == "conversational":
			logger.info("Skipping tool selection for conversational query",
						extra={"business_id": business_id, **query_log_meta(query)})
			return None, [], False, []

		if active_tools:
			selection_message, tool_calls, warnings = self._select_explicit_tools(
				query=query, active_tools=active_tools, tools=tools, business_id=business_id, request=request)
			return selection_message, tool_calls, False, warnings

		selection_message, tool_calls, warnings = await self._select_tools_with_llm(
			query=query,
			tools=tools,
			mcp_context=mcp_context,
			request=request,
			business_id=business_id,
			domain=domain,
			deadline=deadline,
			context_strategy=context_strategy,
		)
		return selection_message, tool_calls, False, warnings

	def _select_explicit_tools(self, *, query: str, active_tools: list, tools: list,
							   business_id: str, request=None) -> tuple:
		"""Build tool calls for frontend-specified active_tools without LLM selection."""
		available_tools_by_identifier = self._available_tools_by_identifier(tools)
		valid_tool_objects = []
		invalid_tools = []
		seen_tool_names = set()
		for identifier in active_tools:
			tool = available_tools_by_identifier.get(identifier)
			if not tool:
				invalid_tools.append(identifier)
				continue
			tool_name = getattr(tool, "name", "")
			if tool_name in seen_tool_names:
				continue
			seen_tool_names.add(tool_name)
			valid_tool_objects.append(tool)

		warnings = []
		if invalid_tools:
			logger.warning("Some active_tools not found in available tools",
						   extra={"business_id": business_id, "invalid_tools": invalid_tools})
			warnings.append(self._stage_warning("INVALID_ACTIVE_TOOLS",
				"Some explicitly selected tools were not available for this request", "tool_selection"))

		tool_calls = [
			{
				"name": getattr(tool, "name", ""),
				"args": self._explicit_tool_args(query=query, tool=tool, request=request),
				"id": str(uuid.uuid4()),
			}
			for tool in valid_tool_objects
			if getattr(tool, "name", "")
		]

		logger.info("Using frontend-specified active_tools, skipping LLM selection",
					extra={"business_id": business_id,
						   "active_tools": [getattr(tool, "name", "") for tool in valid_tool_objects]})
		return None, tool_calls, warnings

	def _explicit_tool_args(self, *, query: str, tool, request=None) -> dict:
		"""Return explicit-tool args without letting prompt context pollute retrieval queries."""
		tool_query=(query or "").strip()
		metadata=getattr(request, "metadata", None) if request is not None else None
		retrieval_query=str((metadata or {}).get("retrieval_query") or "").strip()
		category=self._tool_category(tool)
		retrieval_categories=getattr(self, "retrieval_tool_categories", {"search"}) or {"search"}
		if retrieval_query and (category == "search" or category in retrieval_categories):
			tool_query=retrieval_query
		return {"query": tool_query} if tool_query else {}

	async def _select_tools_with_llm(self, *, query: str, tools: list, mcp_context, request,
									 business_id: str, domain: str, deadline: float,
									 context_strategy) -> tuple:
		"""Run LLM tool selection with deadline-aware fail-open behavior."""
		system_tools = [t for t in tools if self._is_auto_selectable_tool(t)]
		preferred_categories = self._preferred_categories_for_strategy(context_strategy)
		system_tools = self._rank_tools_for_strategy(system_tools, preferred_categories)
		if not system_tools:
			return None, [], [self._stage_warning("NO_SYSTEM_TOOLS_AVAILABLE",
				"No system tools were available for automatic selection", "tool_selection")]

		selection_timeout = self._bounded_timeout(deadline, self.tool_selection_timeout_seconds, min_required=0.75)
		if selection_timeout is None:
			return None, [], [self._stage_warning("TOOL_SELECTION_SKIPPED",
				"Tool selection skipped because the request deadline was nearly exhausted", "tool_selection")]

		try:
			selection = await asyncio.wait_for(
				self.tool_selector.select_tool(
					query,
					system_tools,
					conversation_history=getattr(mcp_context, "history", None) or [],
					conversation_summary=getattr(mcp_context, "summary_memory", None) or "",
					config=getattr(mcp_context, "langchain_config", None),
					business_id=business_id,
					session_id=mcp_context.session_id,
					conversation_id=mcp_context.conversation_id,
					domain=domain,
					document_filenames=trusted_document_filenames(request),
					tool_selection_hint=self._tool_selection_hint(context_strategy, preferred_categories),
				),
				timeout=selection_timeout,
			)
		except asyncio.TimeoutError:
			return None, [], [self._stage_warning("TOOL_SELECTION_TIMEOUT",
				f"Tool selection timed out after {selection_timeout:.1f}s", "tool_selection")]
		except Exception as e:
			logger.warning(f"Tool selection failed: {e}", extra={"business_id": business_id})
			return None, [], [self._stage_warning("TOOL_SELECTION_FAILED",
				f"Tool selection failed: {type(e).__name__}", "tool_selection")]

		return selection.get("selection_message"), selection.get("tool_calls", []), []

	def _preferred_categories_for_strategy(self, context_strategy) -> list[str]:
		query_type = getattr(context_strategy, "query_type", "unknown") if context_strategy else "unknown"
		if query_type == "conversational":
			return []
		if query_type in {"factual", "follow_up"}:
			return ["search", "lookup"]
		if query_type in {"analytical", "comparative"}:
			return ["analysis", "search", "lookup"]
		if query_type == "generative":
			return ["generation", "search", "analysis"]
		return []

	def _rank_tools_for_strategy(self, tools: list, preferred_categories: list[str]) -> list:
		if not tools or not preferred_categories:
			return tools
		category_rank = {category: index for index, category in enumerate(preferred_categories)}

		def _score(index_and_tool: tuple[int, object]) -> tuple[int, int]:
			index, tool = index_and_tool
			category = self._tool_category(tool)
			return (category_rank.get(category, len(category_rank) + 1), index)

		return [tool for _, tool in sorted(enumerate(tools), key=_score)]

	@staticmethod
	def _tool_selection_hint(context_strategy, preferred_categories: list[str]) -> Optional[dict]:
		if not context_strategy and not preferred_categories:
			return None
		return {
			"query_type": getattr(context_strategy, "query_type", None) if context_strategy else None,
			"layout_hint": getattr(context_strategy, "layout_hint", None) if context_strategy else None,
			"preferred_categories": preferred_categories,
		}

	def _resolve_retrieval_tool_name(self, tools: list) -> Optional[str]:
		if not tools:
			return None
		available_by_name = {getattr(tool, "name", ""): tool for tool in tools if getattr(tool, "name", "")}
		for tool in tools:
			name = getattr(tool, "name", "")
			if not self._is_auto_selectable_tool(tool):
				continue
			if self._tool_category(tool) in self.retrieval_tool_categories:
				return name
		for name in self.retrieval_tool_fallbacks:
			if name in available_by_name and self._is_auto_selectable_tool(available_by_name[name]):
				return name
		return None

	def _apply_selection_safety_net(
		self,
		*,
		query: str,
		tool_calls: list[dict],
		tools: list,
		tool_by_name: dict,
		active_tools: list,
		context_strategy,
	) -> tuple[list[dict], list[dict]]:
		"""
		Add conservative deterministic fallbacks when the LLM selector misses an
		obviously necessary capability.
		"""
		if active_tools:
			return tool_calls, []

		warnings: list[dict] = []
		query_type = getattr(context_strategy, "query_type", "unknown") if context_strategy else "unknown"
		query_lower = (query or "").lower()
		selected_names = {call.get("name") for call in tool_calls if call.get("name")}

		retrieval_name = self._resolve_retrieval_tool_name(tools)
		if not tool_calls and retrieval_name and self._looks_document_grounded_query(query_lower, query_type):
			tool_calls = [{
				"id": f"fallback_{uuid.uuid4().hex[:10]}",
				"name": retrieval_name,
				"args": {"query": query},
			}]
			warnings.append({
				"code": "TOOL_SELECTION_FALLBACK",
				"message": f"Inserted {retrieval_name} after empty tool selection for a document-grounded query",
				"stage": "tool_selection",
				"severity": "info",
			})
			selected_names = {retrieval_name}

		draft_tool_name = "draft_generator" if "draft_generator" in tool_by_name else None
		has_generation_tool = any(
			self._tool_category(tool_by_name.get(name)) == "generation"
			for name in selected_names
			if name in tool_by_name
		)
		if (
			draft_tool_name
			and query_type == "generative"
			and not has_generation_tool
			and self._looks_draft_request(query_lower)
		):
			tool_calls.append({
				"id": f"fallback_{uuid.uuid4().hex[:10]}",
				"name": draft_tool_name,
				"args": self._infer_draft_tool_args(query),
			})
			warnings.append({
				"code": "TOOL_SELECTION_FALLBACK",
				"message": f"Inserted {draft_tool_name} for a clear drafting request",
				"stage": "tool_selection",
				"severity": "info",
			})

		return tool_calls, warnings

	def _hydrate_tool_call_args(self, query: str, tool_calls: list[dict], tool_by_name: dict) -> None:
		"""
		Fill in high-confidence missing args for sparse tool selections.

		The selector frequently chooses the right tool while leaving the args
		blank. Hydrating the obvious query/context fields here keeps template
		tools usable without requiring perfect selector JSON every time.
		"""
		for call in tool_calls:
			name = call.get("name")
			if not name:
				continue
			tool = tool_by_name.get(name)
			properties = self._tool_input_properties(tool)
			if not properties:
				continue
			args = dict(call.get("args") or {})
			if "query" in properties and not args.get("query"):
				args["query"] = query
			if name == "draft_generator":
				inferred = self._infer_draft_tool_args(query)
				for key, value in inferred.items():
					if key in properties and not args.get(key):
						args[key] = value
				if "context" in properties and not args.get("context"):
					args["context"] = query
			call["args"] = args

	@staticmethod
	def _looks_document_grounded_query(query_lower: str, query_type: str) -> bool:
		if ToolSelection._is_capability_help_query(query_lower):
			return False
		if query_type == "conversational":
			return False
		return has_explicit_document_intent(query_lower)

	@staticmethod
	def _looks_draft_request(query_lower: str) -> bool:
		draft_markers = ("draft", "write", "generate", "prepare", "create", "notice", "letter", "reply", "memo")
		return any(marker in query_lower for marker in draft_markers)

	@staticmethod
	def _is_capability_help_query(query_lower: str) -> bool:
		query_normalized = " ".join(re.sub(r"[^a-z0-9\s]", " ", query_lower or "").split())
		if not query_normalized:
			return False
		generic_queries = {
			"help",
			"hello",
			"hi",
			"hey",
			"help me",
			"hello what can you do",
			"can you help",
			"what can you do",
			"how can you help",
			"show me what you can do",
		}
		return query_normalized in generic_queries

	@staticmethod
	def _infer_draft_tool_args(query: str) -> dict:
		query_lower = (query or "").lower()
		document_type = "draft"
		if "notice" in query_lower:
			document_type = "notice"
		elif "letter" in query_lower:
			document_type = "letter"
		elif "reply" in query_lower:
			document_type = "reply"
		elif "memo" in query_lower:
			document_type = "memo"
		elif "agreement" in query_lower:
			document_type = "agreement"
		return {
			"document_type": document_type,
			"context": query,
			"tone": "formal",
		}

	@staticmethod
	def _ensure_tool_call_ids(tool_calls: list[dict]) -> None:
		for tool_call in tool_calls:
			if not tool_call.get("id"):
				tool_call["id"] = f"call_{uuid.uuid4().hex[:12]}"
