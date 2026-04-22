"""
MCP Client for Context Engine.

Orchestrates tool discovery, selection, and execution via MCP server.

Architecture:
- Tool Gateway: MCP server exposes get_available_tools and execute_tool
- Business Context: Domain and tier determine which tools are available
- LLM Selection: LLM chooses from filtered tools based on user query

Flow:
1. Load tools via get_available_tools (filtered by domain/tier)
2. LLM selects tools based on query
3. Execute via execute_tool gateway
4. Return results for prompt building
"""

import asyncio
import json
import time
from typing import Optional

from context_engine.client.mcp.interfaces.interfaces import (ToolLoader, ToolSelector, ToolExecutor, PostProcessor,
															 Tracer, MCPTransport, LLMClient)
from context_engine.core.interfaces import ToolExecutorProtocol
from context_engine.models.business_context import BusinessContext
from shared_layer.logging import log_operation, StructuredLogger
from .models import ToolStageResult

logger=StructuredLogger.get_logger("mcp-client")


class MCPClient(ToolExecutorProtocol):
	"""
	MCP client for tool discovery, selection, and execution.

	Flow:
	1. Load tools via get_available_tools (server filters by domain/tier)
	2. LLM selects which tools to call based on user query
	3. Execute selected tools via execute_tool gateway
	4. Return results for prompt building
	"""

	def __init__(self, *, transport: MCPTransport, language_model_client: LLMClient, tool_loader: ToolLoader,
				 tool_selector: ToolSelector, tool_executor: ToolExecutor,
				 postprocessors: Optional[list[PostProcessor]] = None, tracer: Optional[Tracer] = None,
				 timeout: int = 60, request_deadline_seconds: float = 24.0,
				 tool_discovery_timeout_seconds: float = 3.0, tool_selection_timeout_seconds: float = 8.0,
				 tool_execution_timeout_seconds: float = 18.0, recovery_generation_timeout_seconds: float = 2.0,
				 min_recovery_budget_seconds: float = 5.0,
				 retrieval_tool_categories: Optional[list[str]] = None,
				 retrieval_tool_fallbacks: Optional[list[str]] = None, ) -> None:
		self.transport=transport
		self.language_model_client=language_model_client
		self.tool_loader=tool_loader
		self.tool_selector=tool_selector
		self.tool_executor=tool_executor
		self.postprocessors=postprocessors or []
		self.tracer=tracer
		self.timeout=timeout
		self.request_deadline_seconds=max(1.0, float(request_deadline_seconds or 24.0))
		self.tool_discovery_timeout_seconds=max(0.5, float(tool_discovery_timeout_seconds or 3.0))
		self.tool_selection_timeout_seconds=max(0.5, float(tool_selection_timeout_seconds or 8.0))
		self.tool_execution_timeout_seconds=max(1.0, float(tool_execution_timeout_seconds or 18.0))
		self.recovery_generation_timeout_seconds=max(0.5, float(recovery_generation_timeout_seconds or 2.0))
		self.min_recovery_budget_seconds=max(0.0, float(min_recovery_budget_seconds or 0.0))
		self.retrieval_tool_categories={
			c.lower() for c in self._normalize_list(retrieval_tool_categories, default=["search"]) if c
		}
		self.retrieval_tool_fallbacks=[
			name for name in self._normalize_list(retrieval_tool_fallbacks, default=[]) if name
		]

	def run_tools(self, mcp_context) -> ToolStageResult:
		"""
		Synchronous entry point for MCP tool stage.

		Note: Creates new event loop. Use run_tools_async() in async contexts.
		"""
		return asyncio.run(self._run_tools_async(mcp_context))

	@staticmethod
	def _normalize_list(value, *, default: list) -> list:
		if value is None:
			return list(default)
		if isinstance(value, str):
			return [value]
		try:
			return list(value)
		except TypeError:
			return list(default)

	@log_operation(component="MCPClient")
	async def run_tools_async(self, mcp_context) -> ToolStageResult:
		"""
		Asynchronous entry point for MCP tool stage.

		Preferred method for FastAPI handlers.
		"""
		return await self._run_tools_async(mcp_context)

	async def _run_tools_async(self, mcp_context) -> ToolStageResult:
		"""
		Execute the MCP tool stage.

		Flow:
		1. Build immutable business context for this request
		2. Load available tools (server filters by domain/tier)
		3. LLM selects tools based on query
		4. Execute selected tools
		5. Post-process and return results
		"""
		trace_span=None
		request=mcp_context.request
		business_id=request.business_id
		query=request.query
		_warnings=[]
		deadline=time.monotonic() + self.request_deadline_seconds

		# Extract business context from request
		domain=getattr(request, 'domain', 'all')
		tier=getattr(request, 'tier', 'free')

		if self.tracer:
			trace_span=self.tracer.start(name="mcp_tool_stage", user_id=request.user_id, session_id=request.session_id,
										 tags=["mcp", "tools"],
										 input={"query": query, "business_id": business_id, "domain": domain,
												"tier": tier})

		# Extract request-level filters (e.g. document_id for scoped search)
		# These will be injected into tool_call args to flow through to MCP handlers
		request_filters=getattr(request, 'filters', None) or {}
		active_tools=getattr(request, 'active_tools', None)

		try:
			async with self.transport:
				# ─────────────────────────────────────────────────────────────
				# STEP 1: Set business context and load filtered tools
				# Server returns only tools available for this domain/tier
				# ─────────────────────────────────────────────────────────────
				business_context=BusinessContext(business_id=business_id, domain=domain, tier=tier)
				discovery_timeout=self._bounded_timeout(deadline, self.tool_discovery_timeout_seconds,
														min_required=0.25)
				if discovery_timeout is None:
					_warnings.append({"code": "TOOL_DISCOVERY_SKIPPED",
						"message": "Tool discovery skipped because the request deadline was nearly exhausted",
						"stage": "tool_discovery", "severity": "warning"})
					return ToolStageResult(selection_message=None, tool_calls=[], tool_result_messages=[],
										   execution_warnings=_warnings)

				try:
					tools=await asyncio.wait_for(self.tool_loader.load(business_context, use_cache=not bool(active_tools)),
												 timeout=discovery_timeout)
				except asyncio.TimeoutError:
					_warnings.append({"code": "TOOL_DISCOVERY_TIMEOUT",
						"message": f"Tool discovery timed out after {discovery_timeout:.1f}s",
						"stage": "tool_discovery", "severity": "warning"})
					return ToolStageResult(selection_message=None, tool_calls=[], tool_result_messages=[],
										   execution_warnings=_warnings)

				# ─── POLICY: Filter tools by execution policy ────────────────
				policy=getattr(mcp_context, "policy", None)
				if policy:
					if policy.allowed_tools is not None:
						allowed=set(policy.allowed_tools)
						tools=[t for t in tools if getattr(t, 'name', '') in allowed]
					if policy.blocked_tools:
						blocked=set(policy.blocked_tools)
						tools=[t for t in tools if getattr(t, 'name', '') not in blocked]

				logger.info("Tools loaded for business",
							extra={"business_id": business_id, "domain": domain, "tier": tier, "tool_count": len(tools),
								   "tool_names": [getattr(t, 'name', 'unknown') for t in tools]})

				if not tools:
					_warnings.append({"code": "NO_TOOLS_AVAILABLE",
						"message": "No tools were available for this request context",
						"stage": "tool_discovery", "severity": "warning"})
					return ToolStageResult(selection_message=None, tool_calls=[], tool_result_messages=[],
										   execution_warnings=_warnings)

				# ─────────────────────────────────────────────────────────────
				# STEP 2: Tool Selection
				# If active_tools provided by frontend, skip LLM selection
				# Otherwise, LLM selects tools based on query
				# ─────────────────────────────────────────────────────────────
				if active_tools:
					# Frontend specified tools - skip LLM selection (~500ms saved)
					# Validate that requested tools exist in available tools
					available_tool_names={getattr(t, 'name', '') for t in tools}
					valid_tools=[t for t in active_tools if t in available_tool_names]
					invalid_tools=[t for t in active_tools if t not in available_tool_names]

					if invalid_tools:
						logger.warning("Some active_tools not found in available tools",
									   extra={"business_id": business_id, "invalid_tools": invalid_tools})
						_warnings.append({"code": "INVALID_ACTIVE_TOOLS",
							"message": "Some explicitly selected tools were not available for this request",
							"stage": "tool_selection", "severity": "warning"})

					# Generate unique IDs for tool calls (required by ToolMessage)
					import uuid

					# Inject query into tool args so explicitly selected tools have context
					base_args={"query": query} if query else {}
					tool_calls=[{"name": tool_name, "args": base_args.copy(), "id": str(uuid.uuid4())} for tool_name in
								valid_tools]
					selection_message=None

					logger.info("Using frontend-specified active_tools, skipping LLM selection",
								extra={"business_id": business_id, "active_tools": valid_tools})
				else:
					# LLM selects tools based on query
					# IMPORTANT: Exclude custom tools from LLM auto-selection.
					# Custom tools (slug starts with "custom_") only run when
					# explicitly selected by the user via active_tools.
					system_tools=[t for t in tools if not getattr(t, 'name', '').startswith('custom_')]
					context_strategy=getattr(mcp_context, "context_strategy", None)
					preferred_categories=self._preferred_categories_for_strategy(context_strategy)
					system_tools=self._rank_tools_for_strategy(system_tools, preferred_categories)
					if not system_tools:
						_warnings.append({"code": "NO_SYSTEM_TOOLS_AVAILABLE",
							"message": "No system tools were available for automatic selection",
							"stage": "tool_selection", "severity": "warning"})
						selection_message=None
						tool_calls=[]
						selection_timeout=None
					else:
						selection_timeout=self._bounded_timeout(deadline, self.tool_selection_timeout_seconds,
																min_required=0.75)

					conversation_history=getattr(mcp_context, "history", None) or []
					conversation_summary=getattr(mcp_context, "summary_memory", None) or ""

					# Extract document filenames from request (sent by frontend)
					document_filenames=getattr(request, 'document_filenames', None) or []

					if selection_timeout is None:
						if system_tools:
							_warnings.append({"code": "TOOL_SELECTION_SKIPPED",
								"message": "Tool selection skipped because the request deadline was nearly exhausted",
								"stage": "tool_selection", "severity": "warning"})
							selection_message=None
							tool_calls=[]
					else:
						try:
							selection=await asyncio.wait_for(
								self.tool_selector.select_tool(query, system_tools,
															   conversation_history=conversation_history,
															   conversation_summary=conversation_summary,
															   config=getattr(mcp_context, "langchain_config", None),
															   business_id=business_id, session_id=mcp_context.session_id,
															   conversation_id=mcp_context.conversation_id,
															   domain=domain, document_filenames=document_filenames,
															   tool_selection_hint=self._tool_selection_hint(
																   context_strategy, preferred_categories)),
								timeout=selection_timeout)
						except asyncio.TimeoutError:
							_warnings.append({"code": "TOOL_SELECTION_TIMEOUT",
								"message": f"Tool selection timed out after {selection_timeout:.1f}s",
								"stage": "tool_selection", "severity": "warning"})
							selection={"selection_message": None, "tool_calls": []}
						except Exception as e:
							logger.warning(f"Tool selection failed: {e}", extra={"business_id": business_id})
							_warnings.append({"code": "TOOL_SELECTION_FAILED",
								"message": f"Tool selection failed: {type(e).__name__}",
								"stage": "tool_selection", "severity": "warning"})
							selection={"selection_message": None, "tool_calls": []}

						selection_message=selection.get("selection_message")
						tool_calls=selection.get("tool_calls", [])

				# ─── DEDUP: Collapse identical tool calls ────────────────
				# LLM sometimes returns the same tool 5x with identical args.
				# No sane scenario needs that — collapse to 1 call per unique (name, args).
				if len(tool_calls) > 1:
					seen=set()
					deduped=[]
					for tc in tool_calls:
						key=(tc.get("name"), json.dumps(tc.get("args", {}), sort_keys=True))
						if key not in seen:
							seen.add(key)
							deduped.append(tc)
					if len(deduped) < len(tool_calls):
						logger.info(f"Deduped tool calls: {len(tool_calls)} → {len(deduped)}",
									extra={"business_id": business_id,
										   "original": [tc.get("name") for tc in tool_calls],
										   "deduped": [tc.get("name") for tc in deduped]})
						tool_calls=deduped

				logger.info("Tools selected", extra={"business_id": business_id, "selected_count": len(tool_calls),
													 "selected_tools": [tc.get("name") for tc in
																		tool_calls] if tool_calls else [],
													 "selection_mode": "active_tools" if active_tools else "llm",
													 "has_filters": bool(request_filters)})

				# ─── POLICY: Cap tool calls ──────────────────────────────
				if policy and tool_calls:
					max_calls=policy.max_tool_calls
					if len(tool_calls) > max_calls:
						logger.info(f"Policy capping tool calls: {len(tool_calls)} → {max_calls}",
									extra={"business_id": business_id})
						tool_calls=tool_calls[:max_calls]

				# Inject request-level filters (e.g. document_id) into tool call args
				# This ensures filters flow through to MCP tool handlers
				if request_filters:
					for tc in tool_calls:
						if tc.get("args") is None:
							tc["args"]={}
						tc["args"].update(request_filters)

				# ─────────────────────────────────────────────────────────────
				# STEP 3: Execute selected tools
				# ─────────────────────────────────────────────────────────────
				execution_timeout=self._bounded_timeout(deadline, self.tool_execution_timeout_seconds,
														min_required=1.0)
				if tool_calls and execution_timeout is None:
					_warnings.append({"code": "TOOL_EXECUTION_SKIPPED",
						"message": "Tool execution skipped because the request deadline was nearly exhausted",
						"stage": "tool_execution", "severity": "warning"})
					tool_result_messages=[]
				else:
					tool_result_messages=await self.tool_executor.execute(
						tool_calls, tools, config=getattr(mcp_context, "langchain_config", None),
						business_id=business_id, session_id=mcp_context.session_id,
						conversation_id=mcp_context.conversation_id, timeout_override=execution_timeout)

				# ─── RETRIEVAL RECOVERY: Smart query reformulation on empty results ───
				# Instead of blindly retrying the same search, use a cheap LLM call to
				# generate alternative phrasings (synonyms, broader terms, related concepts).
				# This is single-turn intelligence, not multi-step reasoning.
				#
				# Triggers when: all tool results are empty AND user didn't manually pick tools.
				# Does NOT trigger when: user explicitly selected tools (they know what they want).
				called_tool_names={tc.get("name") for tc in tool_calls}
				all_empty=self._are_all_results_empty(tool_result_messages)

				if all_empty and not active_tools:
					retrieval_tool_name=self._resolve_retrieval_tool_name(tools)
					remaining=self._remaining_seconds(deadline)
					if not retrieval_tool_name:
						_warnings.append({"code": "RETRIEVAL_RECOVERY_SKIPPED",
							"message": "Retrieval recovery skipped because no retrieval tool was available",
							"stage": "tool_execution", "severity": "warning"})
					elif remaining < self.min_recovery_budget_seconds:
						_warnings.append({"code": "RETRIEVAL_RECOVERY_SKIPPED",
							"message": "Retrieval recovery skipped because the remaining request budget was too small",
							"stage": "tool_execution", "severity": "warning"})
					else:
						recovered_results, recovery_calls, recovery_warnings=await self._attempt_retrieval_recovery(
							original_query=query, tools=tools, mcp_context=mcp_context,
							called_tool_names=called_tool_names, business_id=business_id,
							request_filters=request_filters, deadline=deadline,
							retrieval_tool_name=retrieval_tool_name)

						if recovered_results:
							tool_result_messages=recovered_results
							tool_calls=recovery_calls
						_warnings.extend(recovery_warnings)
				# ─────────────────────────────────────────────────────────────
				# STEP 4: Post-process results
				# ─────────────────────────────────────────────────────────────
				for postprocessor in self.postprocessors:
					tool_result_messages=postprocessor.process_tool_messages(tool_result_messages)

				if trace_span:
					self.tracer.update(output={"tool_calls": tool_calls, "tool_count": len(tools)})

				return ToolStageResult(selection_message=selection_message, tool_calls=tool_calls,
									   tool_result_messages=tool_result_messages,
									   execution_warnings=_warnings, )

		except Exception as error:
			logger.error(f"MCP tool stage failed: {error}", extra={"business_id": business_id})
			if trace_span:
				self.tracer.update(output={"error": str(error)})
			return ToolStageResult(selection_message=None, tool_calls=[], tool_result_messages=[],
								   debug_logs=[str(error)])
		finally:
			if self.tracer:
				self.tracer.flush()

	@staticmethod
	def _remaining_seconds(deadline: float) -> float:
		return max(0.0, deadline - time.monotonic())

	def _bounded_timeout(self, deadline: float, cap_seconds: float, *, min_required: float) -> Optional[float]:
		remaining=self._remaining_seconds(deadline)
		if remaining < min_required:
			return None
		return min(float(cap_seconds), remaining)

	@staticmethod
	def _tool_metadata(tool) -> dict:
		metadata=getattr(tool, "metadata", None) or {}
		return metadata.get("mcp_tool", {}) or {}

	@staticmethod
	def _tool_category(tool) -> str:
		return str(MCPClient._tool_metadata(tool).get("category", "") or "").lower()

	def _preferred_categories_for_strategy(self, context_strategy) -> list[str]:
		query_type=getattr(context_strategy, "query_type", "unknown") if context_strategy else "unknown"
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
		category_rank={category: index for index, category in enumerate(preferred_categories)}

		def _score(index_and_tool: tuple[int, object]) -> tuple[int, int]:
			index, tool=index_and_tool
			category=self._tool_category(tool)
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
		available_by_name={getattr(tool, "name", ""): tool for tool in tools if getattr(tool, "name", "")}
		for tool in tools:
			name=getattr(tool, "name", "")
			if name.startswith("custom_"):
				continue
			if self._tool_category(tool) in self.retrieval_tool_categories:
				return name
		for name in self.retrieval_tool_fallbacks:
			if name in available_by_name and not name.startswith("custom_"):
				return name
		return None

	async def _attempt_retrieval_recovery(self, *, original_query: str, tools, mcp_context,
										   called_tool_names: set, business_id: str,
										   request_filters: dict, deadline: float,
										   retrieval_tool_name: str) -> tuple:
		"""
		Smart retrieval recovery when all tool results are empty.

		Instead of blindly retrying the same query, uses a cheap LLM call to
		generate 2-3 alternative phrasings (synonyms, broader terms, related
		concepts), then runs the configured retrieval tool with each in parallel.

		This is single-turn intelligence — one recovery attempt, not a loop.
		If recovery also returns nothing, the LLM gets empty results and
		responds honestly.

		Returns:
			Tuple of (recovered_messages, recovery_calls, warnings).
			If recovery fails or finds nothing, returns ([], [], [warning]).
		"""
		import uuid

		warnings = []

		# Step 1: If the retrieval tool wasn't even tried, try it with the original query first
		if retrieval_tool_name not in called_tool_names:
			logger.info("Original tools returned empty — trying retrieval tool with original query",
						extra={"business_id": business_id, "retrieval_tool": retrieval_tool_name,
							   "original_tools": list(called_tool_names)})

			execution_timeout=self._bounded_timeout(deadline, self.tool_execution_timeout_seconds,
													min_required=1.0)
			if execution_timeout is None:
				warnings.append({"code": "RETRIEVAL_RECOVERY_SKIPPED",
					"message": "Retrieval recovery skipped before original-query fallback because the request deadline was nearly exhausted",
					"stage": "tool_execution", "severity": "warning"})
				return [], [], warnings

			original_call = [{"name": retrieval_tool_name, "args": {"query": original_query, **request_filters},
							  "id": str(uuid.uuid4())}]
			original_results = await self.tool_executor.execute(
				original_call, tools, config=getattr(mcp_context, "langchain_config", None),
				business_id=business_id, session_id=mcp_context.session_id,
				conversation_id=mcp_context.conversation_id, timeout_override=execution_timeout)

			# Check if original query found something
			has_results = not self._are_all_results_empty(original_results)

			if has_results:
				warnings.append({"code": "TOOL_FALLBACK_USED",
					"message": f"Original tools returned empty; retrieval tool '{retrieval_tool_name}' found results",
					"stage": "tool_execution", "severity": "info"})
				return original_results, original_call, warnings

		# Step 2: Generate alternative queries using the LLM client
		# Reuse the language_model_client already injected into MCPClient
		generation_timeout=self._bounded_timeout(deadline, self.recovery_generation_timeout_seconds,
												 min_required=0.5)
		if generation_timeout is None:
			warnings.append({"code": "RETRIEVAL_RECOVERY_SKIPPED",
				"message": "Retrieval recovery skipped before alternative generation because the request deadline was nearly exhausted",
				"stage": "tool_execution", "severity": "warning"})
			return [], [], warnings

		try:
			alternatives = await asyncio.wait_for(
				self._generate_alternative_queries(original_query, mcp_context),
				timeout=generation_timeout)
		except Exception as e:
			logger.warning(f"Alternative query generation failed: {e}",
						   extra={"business_id": business_id})
			warnings.append({"code": "RETRIEVAL_RECOVERY_FAILED",
				"message": f"Could not generate alternative queries: {e}",
				"stage": "tool_execution", "severity": "warning"})
			return [], [], warnings

		if not alternatives:
			return [], [], warnings

		logger.info(f"Retrieval recovery: trying {len(alternatives)} alternative queries",
					extra={"business_id": business_id, "original": original_query,
						   "alternatives": alternatives})

		# Step 3: Execute the retrieval tool with each alternative in parallel
		execution_timeout=self._bounded_timeout(deadline, self.tool_execution_timeout_seconds,
												min_required=1.0)
		if execution_timeout is None:
			warnings.append({"code": "RETRIEVAL_RECOVERY_SKIPPED",
				"message": "Retrieval recovery skipped before alternative execution because the request deadline was nearly exhausted",
				"stage": "tool_execution", "severity": "warning"})
			return [], [], warnings

		recovery_calls = [
			{"name": retrieval_tool_name, "args": {"query": alt, **request_filters},
			 "id": str(uuid.uuid4())}
			for alt in alternatives
		]

		recovery_results = await self.tool_executor.execute(
			recovery_calls, tools, config=getattr(mcp_context, "langchain_config", None),
			business_id=business_id, session_id=mcp_context.session_id,
			conversation_id=mcp_context.conversation_id, timeout_override=execution_timeout)

		# Step 4: Check if any alternative found results
		non_empty = [
			(msg, call) for msg, call in zip(recovery_results, recovery_calls)
			if not self._are_all_results_empty([msg])
		]

		if non_empty:
			# Return the best results (first non-empty — they're already relevance-sorted by MCP)
			best_msg, best_call = non_empty[0]
			alt_query = best_call["args"]["query"]

			warnings.append({"code": "RETRIEVAL_RECOVERY_USED",
				"message": f"Original search returned empty. Found results using: '{alt_query}'",
				"stage": "tool_execution", "severity": "info"})

			logger.info(f"Retrieval recovery succeeded with alternative query",
						extra={"business_id": business_id, "original": original_query,
							   "successful_alternative": alt_query})

			return [best_msg], [best_call], warnings

		# Recovery found nothing either — return empty, LLM will respond honestly
		warnings.append({"code": "RETRIEVAL_RECOVERY_EXHAUSTED",
			"message": f"Tried {len(alternatives)} alternative queries, none found results",
			"stage": "tool_execution", "severity": "warning"})
		return [], [], warnings

	@staticmethod
	def _are_all_results_empty(messages: list) -> bool:
		"""
		Check if all tool result messages are semantically empty.

		Handles multiple result formats:
		- Empty/null/whitespace strings
		- JSON with empty raw_chunks: {"success": true, "data": {"raw_chunks": []}}
		- Error responses: {"success": false, ...}
		- Plain text "No results found" variants

		Returns True if ALL messages are empty/useless. Returns False if
		any message has meaningful content.
		"""
		if not messages:
			return True

		trivial_values = {"", "{}", "null", "None", "No results found", "[]"}

		for msg in messages:
			content = getattr(msg, "content", None)
			if not content or not content.strip():
				continue

			stripped = content.strip()
			if stripped in trivial_values:
				continue

			# Try parsing as JSON to check for semantically empty payloads
			try:
				parsed = json.loads(stripped)
				if isinstance(parsed, dict):
					# Check for empty raw_chunks (search returned nothing)
					if "raw_chunks" in parsed and not parsed["raw_chunks"]:
						continue
					# Check for explicit failure
					if parsed.get("success") is False:
						continue
					# Check for empty data
					data = parsed.get("data")
					if data is not None:
						if isinstance(data, dict) and "raw_chunks" in data and not data["raw_chunks"]:
							continue
						if not data:
							continue
				# If we got here, the JSON has real content
				return False
			except (json.JSONDecodeError, TypeError):
				# Not JSON — if it's a non-trivial string, it has content
				if len(stripped) > 20:
					return False

		return True

	async def _generate_alternative_queries(self, original_query: str, mcp_context) -> list:
		"""
		Generate 2-3 alternative search queries using the LLM.

		Uses conversation context (summary + domain) to generate smarter
		alternatives — not just synonyms, but contextually relevant rephrasing.

		Returns a list of alternative query strings (max 3).
		"""
		from langchain_core.messages import SystemMessage, HumanMessage

		summary = getattr(mcp_context, "summary_memory", "") or ""
		domain = getattr(mcp_context.request, "domain", "all") or "all"

		system_prompt = (
			"You generate alternative search queries when the original search returned no results. "
			"Your alternatives should use different terminology, broader terms, or related concepts "
			"that might match the same information in professional documents.\n\n"
			"RULES:\n"
			"- Generate exactly 3 alternatives\n"
			"- Each should approach the topic from a different angle\n"
			"- Use professional vocabulary appropriate for the domain\n"
			"- Keep each alternative concise (under 15 words)\n"
			"- Do NOT repeat the original query\n\n"
			"Respond with ONLY a JSON array of strings, no explanation:\n"
			'["alternative 1", "alternative 2", "alternative 3"]'
		)

		context_parts = [f"Original query that returned no results: \"{original_query}\""]
		if summary:
			context_parts.append(f"Session context: {summary[:500]}")
		if domain and domain != "all":
			context_parts.append(f"Professional domain: {domain}")

		messages = [
			SystemMessage(content=system_prompt),
			HumanMessage(content="\n".join(context_parts))
		]

		response = await asyncio.to_thread(
			self.language_model_client.invoke, messages)
		raw = getattr(response, "content", "") or ""

		# Parse JSON array
		try:
			text = raw.strip()
			if text.startswith("```"):
				text = text.split("\n", 1)[-1]
			if text.endswith("```"):
				text = text.rsplit("```", 1)[0]
			alternatives = json.loads(text.strip())
			if isinstance(alternatives, list):
				return [str(a).strip() for a in alternatives[:3] if a and str(a).strip()]
		except (json.JSONDecodeError, ValueError):
			logger.warning(f"Failed to parse alternative queries: {raw[:200]}")

		return []
