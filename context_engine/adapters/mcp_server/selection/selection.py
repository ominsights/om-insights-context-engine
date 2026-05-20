"""Tool selection delegate for MCPServerToolStageAdapter."""

import asyncio
import re
import uuid
from typing import Optional

from context_engine.observability.safe_payloads import query_log_meta
from context_engine.adapters.mcp_server.delegates import ToolStageDelegate
from context_engine.scope import (
	has_explicit_document_intent,
	has_trusted_document_scope,
	request_filters,
	trusted_document_filenames,
)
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
		preferred_categories = self._preferred_categories_for_strategy(context_strategy, request=request)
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
					tool_selection_hint=self._tool_selection_hint(
						context_strategy,
						preferred_categories,
						evidence_scope_hint=self._evidence_scope_hint(request),
					),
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

	def _preferred_categories_for_strategy(self, context_strategy, *, request=None) -> list[str]:
		query_type = getattr(context_strategy, "query_type", "unknown") if context_strategy else "unknown"
		if query_type == "conversational":
			return []
		has_evidence_scope = self._has_concrete_evidence_scope(context_strategy, request=request)
		if query_type in {"factual", "follow_up"}:
			if has_evidence_scope:
				return ["retrieval", "search", "lookup", "analysis", "extraction", "research"]
			return ["research", "lookup", "analysis", "retrieval", "search", "extraction"]
		if query_type in {"analytical", "comparative"}:
			if has_evidence_scope:
				return ["analysis", "extraction", "retrieval", "search", "research", "lookup"]
			return ["analysis", "research", "lookup", "retrieval", "search", "extraction"]
		if query_type == "generative":
			if has_evidence_scope:
				return ["generation", "retrieval", "search", "analysis", "extraction", "research"]
			return ["generation", "research", "analysis", "lookup", "retrieval", "search", "extraction"]
		return []

	@staticmethod
	def _has_concrete_evidence_scope(context_strategy, *, request=None) -> bool:
		"""Return whether this turn has executable document/project scope."""
		if request is not None and has_trusted_document_scope(request):
			return True
		if not context_strategy:
			return False
		active_focus = getattr(context_strategy, "active_focus", None)
		focus_type = getattr(active_focus, "focus_type", None)
		return focus_type in {"document", "multi_document", "project"}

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
	def _tool_selection_hint(
		context_strategy,
		preferred_categories: list[str],
		*,
		evidence_scope_hint: Optional[dict] = None,
	) -> Optional[dict]:
		if not context_strategy and not preferred_categories and not evidence_scope_hint:
			return None
		return {
			"query_type": getattr(context_strategy, "query_type", None) if context_strategy else None,
			"layout_hint": getattr(context_strategy, "layout_hint", None) if context_strategy else None,
			"needs_cross_session": bool(getattr(context_strategy, "needs_cross_session", False))
			if context_strategy
			else False,
			"preferred_categories": preferred_categories,
			"evidence_scope": evidence_scope_hint or {},
		}

	@staticmethod
	def _evidence_scope_hint(request) -> dict:
		"""Build a non-sensitive trusted-scope hint for the LLM selector."""
		filters = request_filters(request)
		document_ids = filters.get("document_ids")
		if isinstance(document_ids, (list, tuple, set)):
			document_count = len([value for value in document_ids if str(value or "").strip()])
		elif document_ids:
			document_count = 1
		else:
			document_count = 1 if filters.get("document_id") else 0
		scope_fields = [
			field for field in ("document_id", "document_ids", "project_id")
			if field in filters and filters.get(field) not in (None, "", [])
		]
		return {
			"has_scope": bool(scope_fields),
			"scope_fields": scope_fields,
			"document_count": document_count,
			"has_project_scope": bool(filters.get("project_id")),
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
		mcp_context=None,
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

		retrieval_name = self._resolve_retrieval_tool_name(tools)
		request = getattr(mcp_context, "request", None) if mcp_context is not None else None
		if not tool_calls and retrieval_name and self._looks_document_grounded_query(query_lower, query_type, request):
			tool_calls = [{
				"id": f"fallback_{uuid.uuid4().hex[:10]}",
				"name": retrieval_name,
				"args": {"query": query},
			}]
			warnings.append({
				"code": "TOOL_SELECTION_FALLBACK",
				"message": f"Inserted {retrieval_name} after empty tool selection for a scoped document-grounded query",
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
			schema_properties = self._tool_input_schema_properties(tool)
			if not properties:
				continue
			args = dict(call.get("args") or {})
			if "query" in properties and not args.get("query"):
				args["query"] = query
			self._apply_schema_default_args(args, schema_properties)
			self._coerce_enum_args(args=args, schema_properties=schema_properties)
			call["args"] = args

	def _tool_input_schema_properties(self, tool) -> dict:
		metadata = self._tool_metadata(tool)
		schema = metadata.get("input_schema") or {}
		properties = schema.get("properties") or {}
		return properties if isinstance(properties, dict) else {}

	@staticmethod
	def _apply_schema_default_args(args: dict, schema_properties: dict) -> None:
		"""Apply declared JSON-schema defaults without inferring domain intent."""
		for key, definition in (schema_properties or {}).items():
			if key in args and args.get(key) is not None:
				continue
			if isinstance(definition, dict) and "default" in definition:
				args[key] = definition["default"]

	def _coerce_enum_args(self, *, args: dict, schema_properties: dict) -> None:
		"""Normalize selector-proposed args to the tool's declared enum contract."""
		for key, definition in (schema_properties or {}).items():
			if key not in args or not isinstance(definition, dict):
				continue
			allowed = definition.get("enum")
			if not allowed or args.get(key) in allowed:
				continue
			normalized = self._coerced_enum_value(
				key=key,
				value=str(args.get(key) or ""),
				allowed=[str(item) for item in allowed],
				default=str(definition.get("default") or ""),
			)
			if normalized in allowed:
				args[key] = normalized

	def _coerced_enum_value(
		self,
		*,
		key: str,
		value: str,
		allowed: list[str],
		default: str,
	) -> str:
		value_lower = value.lower()
		allowed_set = set(allowed)
		if key == "max_length":
			if any(marker in value_lower for marker in ("detail", "extended", "comprehensive", "full", "long")):
				return "detailed" if "detailed" in allowed_set else (default or allowed[0])
			if any(marker in value_lower for marker in ("brief", "short", "quick")):
				return "brief" if "brief" in allowed_set else (default or allowed[0])
			return default if default in allowed_set else allowed[0]
		return default if default in allowed_set else allowed[0]

	@staticmethod
	def _looks_document_grounded_query(query_lower: str, query_type: str, request=None) -> bool:
		if ToolSelection._is_capability_help_query(query_lower):
			return False
		if query_type == "conversational":
			return False
		return has_explicit_document_intent(query_lower) or has_trusted_document_scope(request)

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
	def _ensure_tool_call_ids(tool_calls: list[dict]) -> None:
		for tool_call in tool_calls:
			if not tool_call.get("id"):
				tool_call["id"] = f"call_{uuid.uuid4().hex[:12]}"
