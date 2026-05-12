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
import re
import time
import uuid
from typing import Optional

from context_engine.client.mcp.interfaces.interfaces import (ToolLoader, ToolSelector, ToolExecutor, PostProcessor,
															 Tracer, MCPTransport, LLMClient)
from context_engine.core.interfaces import ToolExecutorProtocol
from context_engine.models.business_context import BusinessContext
from context_engine.observability.safe_payloads import query_log_meta, text_list_log_meta, text_log_meta
from shared_layer.logging import log_operation, StructuredLogger
from .artifacts import (
	ArtifactBoard,
	accepted_context_contract,
	build_artifacts_from_result,
	provided_artifacts,
	required_artifacts,
)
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
				 retrieval_tool_fallbacks: Optional[list[str]] = None,
				 auto_materialization_enabled: bool = True,
				 auto_materialization_max_insertions: int = 1,
				 auto_materialization_allowed_side_effects: Optional[list[str]] = None, ) -> None:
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
		self.auto_materialization_enabled=bool(auto_materialization_enabled)
		self.auto_materialization_max_insertions=max(0, int(auto_materialization_max_insertions or 1))
		self.auto_materialization_allowed_side_effects={
			s.lower() for s in self._normalize_list(auto_materialization_allowed_side_effects, default=["none", "read"]) if s
		}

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

		Step order is intentionally explicit:
		1. Discover tools through MCP and apply execution policy
		2. Select tools via generic-help, active_tools, or LLM selection path
		3. Prepare tool calls: safety net, ids, args, dedupe, policy cap, filters, budgets
		4. Execute selected tools within the remaining deadline
		5. Attempt bounded retrieval recovery only when all results are empty
		6. Post-process results and return the typed stage result
		"""
		trace_span=None
		request=mcp_context.request
		request_values=self._tool_stage_request_values(request)
		business_id=request_values["business_id"]
		query=request_values["query"]
		domain=request_values["domain"]
		tier=request_values["tier"]
		request_filters=request_values["request_filters"]
		active_tools=request_values["active_tools"]
		warnings=[]
		deadline=time.monotonic() + self.request_deadline_seconds

		if self.tracer:
			trace_span=self.tracer.start(name="mcp_tool_stage", user_id=request.user_id, session_id=request.session_id,
										 tags=["mcp", "tools"],
										 input={**query_log_meta(query), "business_id": business_id, "domain": domain,
												"tier": tier})

		try:
			async with self.transport:
				policy=getattr(mcp_context, "policy", None)
				context_strategy=getattr(mcp_context, "context_strategy", None)
				tools, early_result=await self._discover_available_tools(
					business_id=business_id,
					domain=domain,
					tier=tier,
					active_tools=active_tools,
					policy=policy,
					deadline=deadline,
					warnings=warnings,
				)
				if early_result:
					return early_result

				tool_by_name={getattr(tool, "name", ""): tool for tool in tools}
				selection_message, tool_calls, generic_help_query, selection_warnings=await self._select_tool_calls(
					query=query,
					tools=tools,
					mcp_context=mcp_context,
					request=request,
					business_id=business_id,
					domain=domain,
					active_tools=active_tools,
					deadline=deadline,
					context_strategy=context_strategy,
				)
				warnings.extend(selection_warnings)

				tool_calls, preparation_warnings=self._prepare_tool_calls(
					query=query,
					tool_calls=tool_calls,
					tools=tools,
					tool_by_name=tool_by_name,
					active_tools=active_tools,
					request_filters=request_filters,
					policy=policy,
					context_strategy=context_strategy,
					mcp_context=mcp_context,
					business_id=business_id,
				)
				warnings.extend(preparation_warnings)

				tool_result_messages, tool_calls, execution_warnings=await self._execute_selected_tools(
					tool_calls=tool_calls,
					tools=tools,
					mcp_context=mcp_context,
					business_id=business_id,
					deadline=deadline,
				)
				warnings.extend(execution_warnings)

				tool_result_messages, tool_calls, recovery_warnings=await self._maybe_recover_retrieval(
					query=query,
					tool_result_messages=tool_result_messages,
					tool_calls=tool_calls,
					tools=tools,
					mcp_context=mcp_context,
					business_id=business_id,
					request_filters=request_filters,
					active_tools=active_tools,
					generic_help_query=generic_help_query,
					deadline=deadline,
				)
				warnings.extend(recovery_warnings)

				tool_result_messages=self._postprocess_tool_messages(tool_result_messages)

				if trace_span:
					self.tracer.update(output={"tool_calls": tool_calls, "tool_count": len(tools)})

				return ToolStageResult(selection_message=selection_message, tool_calls=tool_calls,
									   tool_result_messages=tool_result_messages,
									   tool_metadata_by_name=self._tool_metadata_by_name(tools),
									   execution_warnings=warnings, )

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
	def _tool_stage_request_values(request) -> dict:
		"""Extract stable request values used throughout the MCP tool stage."""
		return {
			"business_id": request.business_id,
			"query": request.query,
			"domain": getattr(request, 'domain', 'all'),
			"tier": getattr(request, 'tier', 'free'),
			"request_filters": getattr(request, 'filters', None) or {},
			"active_tools": getattr(request, 'active_tools', None),
		}

	@staticmethod
	def _stage_warning(code: str, message: str, stage: str, severity: str = "warning") -> dict:
		return {"code": code, "message": message, "stage": stage, "severity": severity}

	@staticmethod
	def _empty_stage_result(warnings: list[dict]) -> ToolStageResult:
		return ToolStageResult(selection_message=None, tool_calls=[], tool_result_messages=[],
							   execution_warnings=warnings)

	async def _discover_available_tools(self, *, business_id: str, domain: str, tier: str, active_tools,
									   policy, deadline: float, warnings: list[dict]) -> tuple[list, Optional[ToolStageResult]]:
		"""Load tools through MCP, apply policy, and return an early fail-open result when needed."""
		business_context=BusinessContext(business_id=business_id, domain=domain, tier=tier)
		discovery_timeout=self._bounded_timeout(deadline, self.tool_discovery_timeout_seconds, min_required=0.25)
		if discovery_timeout is None:
			warnings.append(self._stage_warning("TOOL_DISCOVERY_SKIPPED",
				"Tool discovery skipped because the request deadline was nearly exhausted", "tool_discovery"))
			return [], self._empty_stage_result(warnings)

		try:
			tools=await self._load_tools_with_reconnect(
				business_context=business_context,
				use_cache=not bool(active_tools),
				deadline=deadline,
				discovery_timeout=discovery_timeout,
				warnings=warnings,
			)
		except asyncio.TimeoutError:
			warnings.append(self._stage_warning("TOOL_DISCOVERY_TIMEOUT",
				f"Tool discovery timed out after {discovery_timeout:.1f}s", "tool_discovery"))
			return [], self._empty_stage_result(warnings)

		tools=self._filter_tools_by_policy(tools, policy)
		logger.info("Tools loaded for business",
					extra={"business_id": business_id, "domain": domain, "tier": tier, "tool_count": len(tools),
						   "tool_names": [getattr(t, 'name', 'unknown') for t in tools]})

		if not tools:
			warnings.append(self._stage_warning("NO_TOOLS_AVAILABLE",
				"No tools were available for this request context", "tool_discovery"))
			return [], self._empty_stage_result(warnings)

		return tools, None

	@staticmethod
	def _filter_tools_by_policy(tools: list, policy) -> list:
		if not policy:
			return tools
		filtered=tools
		if policy.allowed_tools is not None:
			allowed=set(policy.allowed_tools)
			filtered=[t for t in filtered if getattr(t, 'name', '') in allowed]
		if policy.blocked_tools:
			blocked=set(policy.blocked_tools)
			filtered=[t for t in filtered if getattr(t, 'name', '') not in blocked]
		return filtered

	async def _select_tool_calls(self, *, query: str, tools: list, mcp_context, request, business_id: str,
								 domain: str, active_tools, deadline: float, context_strategy) -> tuple:
		"""Select tool calls through the correct request path."""
		query_lower=(query or "").strip().lower()
		generic_help_query=not active_tools and self._is_capability_help_query(query_lower)
		if generic_help_query:
			logger.info("Skipping tool selection for generic help query",
						extra={"business_id": business_id, **query_log_meta(query)})
			return None, [], True, [
				self._stage_warning("CAPABILITY_HELP_NO_TOOLS",
					"Skipped tool selection for a generic capability-help query", "tool_selection", "info")
			]
		query_type=getattr(context_strategy, "query_type", None) if context_strategy else None
		if not active_tools and query_type == "conversational":
			logger.info("Skipping tool selection for conversational query",
						extra={"business_id": business_id, **query_log_meta(query)})
			return None, [], False, []

		if active_tools:
			selection_message, tool_calls, warnings=self._select_explicit_tools(
				query=query, active_tools=active_tools, tools=tools, business_id=business_id)
			return selection_message, tool_calls, False, warnings

		selection_message, tool_calls, warnings=await self._select_tools_with_llm(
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
							   business_id: str) -> tuple:
		"""Build tool calls for frontend-specified active_tools without LLM selection."""
		available_tools_by_identifier=self._available_tools_by_identifier(tools)
		valid_tool_objects=[]
		invalid_tools=[]
		seen_tool_names=set()
		for identifier in active_tools:
			tool=available_tools_by_identifier.get(identifier)
			if not tool:
				invalid_tools.append(identifier)
				continue
			tool_name=getattr(tool, "name", "")
			if tool_name in seen_tool_names:
				continue
			seen_tool_names.add(tool_name)
			valid_tool_objects.append(tool)

		warnings=[]
		if invalid_tools:
			logger.warning("Some active_tools not found in available tools",
						   extra={"business_id": business_id, "invalid_tools": invalid_tools})
			warnings.append(self._stage_warning("INVALID_ACTIVE_TOOLS",
				"Some explicitly selected tools were not available for this request", "tool_selection"))

		base_args={"query": query} if query else {}
		tool_calls=[
			{"name": getattr(tool, "name", ""), "args": base_args.copy(), "id": str(uuid.uuid4())}
			for tool in valid_tool_objects
			if getattr(tool, "name", "")
		]

		logger.info("Using frontend-specified active_tools, skipping LLM selection",
					extra={"business_id": business_id,
						   "active_tools": [getattr(tool, "name", "") for tool in valid_tool_objects]})
		return None, tool_calls, warnings

	async def _select_tools_with_llm(self, *, query: str, tools: list, mcp_context, request,
									 business_id: str, domain: str, deadline: float,
									 context_strategy) -> tuple:
		"""Run LLM tool selection with deadline-aware fail-open behavior."""
		system_tools=[t for t in tools if self._is_auto_selectable_tool(t)]
		preferred_categories=self._preferred_categories_for_strategy(context_strategy)
		system_tools=self._rank_tools_for_strategy(system_tools, preferred_categories)
		if not system_tools:
			return None, [], [self._stage_warning("NO_SYSTEM_TOOLS_AVAILABLE",
				"No system tools were available for automatic selection", "tool_selection")]

		selection_timeout=self._bounded_timeout(deadline, self.tool_selection_timeout_seconds, min_required=0.75)
		if selection_timeout is None:
			return None, [], [self._stage_warning("TOOL_SELECTION_SKIPPED",
				"Tool selection skipped because the request deadline was nearly exhausted", "tool_selection")]

		try:
			selection=await asyncio.wait_for(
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
					document_filenames=getattr(request, 'document_filenames', None) or [],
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

	def _prepare_tool_calls(self, *, query: str, tool_calls: list[dict], tools: list, tool_by_name: dict,
							active_tools, request_filters: dict, policy, context_strategy, mcp_context,
							business_id: str) -> tuple[list[dict], list[dict]]:
		"""Normalize selected calls before execution while preserving the historical operation order."""
		tool_calls=list(tool_calls or [])
		tool_calls, warnings=self._apply_selection_safety_net(
			query=query,
			tool_calls=tool_calls,
			tools=tools,
			tool_by_name=tool_by_name,
			active_tools=active_tools,
			context_strategy=context_strategy,
		)
		self._ensure_tool_call_ids(tool_calls)
		self._hydrate_tool_call_args(query, tool_calls, tool_by_name)
		tool_calls=self._dedupe_identical_tool_calls(tool_calls, business_id)
		tool_calls=self._collapse_duplicate_read_only_calls(tool_calls, tool_by_name, active_tools, business_id)
		tool_calls=self._prefer_evidence_provider_for_multi_document_overview(
			query, tool_calls, tools, active_tools, mcp_context, business_id
		)
		self._log_selected_tools(tool_calls, active_tools, request_filters, business_id)
		tool_calls=self._cap_tool_calls_by_policy(tool_calls, policy, business_id)
		self._inject_request_filters(tool_calls, tool_by_name, request_filters)
		self._inject_request_document_scope(tool_calls, tool_by_name, mcp_context, business_id)
		self._apply_result_budget_hints(tool_calls, tools, mcp_context)
		return tool_calls, warnings

	def _dedupe_identical_tool_calls(self, tool_calls: list[dict], business_id: str) -> list[dict]:
		if len(tool_calls) <= 1:
			return tool_calls
		seen=set()
		deduped=[]
		for tc in tool_calls:
			key=(tc.get("name"), json.dumps(tc.get("args", {}), sort_keys=True))
			if key not in seen:
				seen.add(key)
				deduped.append(tc)
		if len(deduped) < len(tool_calls):
			logger.info(f"Deduped tool calls: {len(tool_calls)} -> {len(deduped)}",
						extra={"business_id": business_id,
							   "original": [tc.get("name") for tc in tool_calls],
							   "deduped": [tc.get("name") for tc in deduped]})
		return deduped

	def _collapse_duplicate_read_only_calls(self, tool_calls: list[dict], tool_by_name: dict,
										   active_tools, business_id: str) -> list[dict]:
		if len(tool_calls) <= 1:
			return tool_calls
		seen_names=set()
		deduped_by_name=[]
		collapsed=False
		for tc in tool_calls:
			name=tc.get("name")
			tool=tool_by_name.get(name)
			metadata=self._tool_metadata(tool)
			side_effect=str(metadata.get("side_effect", "") or "read").lower()
			allow_multi_select=bool(metadata.get("allow_multi_select", False))
			if not active_tools and side_effect == "read" and not allow_multi_select:
				if name in seen_names:
					collapsed=True
					continue
				seen_names.add(name)
			deduped_by_name.append(tc)
		if collapsed:
			logger.info(
				f"Collapsed duplicate read-only tool selections: {len(tool_calls)} -> {len(deduped_by_name)}",
				extra={
					"business_id": business_id,
					"original": [tc.get("name") for tc in tool_calls],
					"deduped": [tc.get("name") for tc in deduped_by_name],
				},
			)
		return deduped_by_name

	def _prefer_evidence_provider_for_multi_document_overview(
		self,
		query: str,
		tool_calls: list[dict],
		tools: list,
		active_tools,
		mcp_context,
		business_id: str,
	) -> list[dict]:
		if active_tools or not tool_calls:
			return tool_calls
		if not self._is_request_multi_document_overview(query, mcp_context):
			return tool_calls
		provider=self._find_scoped_evidence_provider_tool(tools)
		if not provider:
			return tool_calls
		provider_name=getattr(provider, "name", "")
		if [call.get("name") for call in tool_calls] == [provider_name]:
			return tool_calls
		logger.info(
			"Using scoped evidence provider only for multi-document overview",
			extra={
				"business_id": business_id,
				"provider_tool": provider_name,
				"original_tools": [call.get("name") for call in tool_calls],
				"document_count": len(self._request_document_scope_values(mcp_context)),
			},
		)
		return [{"name": provider_name, "args": {"query": query}, "id": str(uuid.uuid4())}]

	def _find_scoped_evidence_provider_tool(self, tools: list):
		"""Select a list-scoped evidence provider from tool metadata, not tool names."""
		candidates=[]
		for index, tool in enumerate(tools or []):
			name=getattr(tool, "name", "")
			if not name or not self._is_auto_selectable_tool(tool):
				continue
			if not self._supports_document_list_scope(tool):
				continue
			metadata=self._tool_metadata(tool)
			side_effect=str(metadata.get("side_effect", "") or "read").lower()
			if side_effect not in {"", "none", "read"}:
				continue
			provides=set(provided_artifacts(metadata))
			contract_role=str(metadata.get("contract_role") or "").lower()
			category=self._tool_category(tool)
			is_evidence_provider=(
				"evidence_chunks" in provides
				or contract_role in {"evidence_provider", "evidence-producer", "producer"}
				or category in self.retrieval_tool_categories
			)
			if not is_evidence_provider:
				continue
			score=0
			if "evidence_chunks" in provides:
				score-=3
			if contract_role in {"evidence_provider", "evidence-producer"}:
				score-=2
			if category in self.retrieval_tool_categories:
				score-=1
			candidates.append((score, index, tool))
		if not candidates:
			return None
		candidates.sort(key=lambda item: (item[0], item[1]))
		return candidates[0][2]

	@staticmethod
	def _log_selected_tools(tool_calls: list[dict], active_tools, request_filters: dict, business_id: str) -> None:
		logger.info("Tools selected", extra={"business_id": business_id, "selected_count": len(tool_calls),
											 "selected_tools": [tc.get("name") for tc in tool_calls] if tool_calls else [],
											 "selection_mode": "active_tools" if active_tools else "llm",
											 "has_filters": bool(request_filters)})

	@staticmethod
	def _cap_tool_calls_by_policy(tool_calls: list[dict], policy, business_id: str) -> list[dict]:
		if not policy or not tool_calls:
			return tool_calls
		max_calls=policy.max_tool_calls
		if len(tool_calls) > max_calls:
			logger.info(f"Policy capping tool calls: {len(tool_calls)} -> {max_calls}",
						extra={"business_id": business_id})
			return tool_calls[:max_calls]
		return tool_calls

	def _inject_request_filters(self, tool_calls: list[dict], tool_by_name: dict, request_filters: dict) -> None:
		"""Push request-level filters such as document_id/project_id into MCP tool args."""
		if not request_filters:
			return
		for tc in tool_calls:
			tool=tool_by_name.get(tc.get("name"))
			properties=self._tool_input_properties(tool)
			if not properties:
				continue
			declared_filters={key: value for key, value in request_filters.items() if key in properties}
			if not declared_filters:
				continue
			if tc.get("args") is None:
				tc["args"]={}
			tc["args"].update(declared_filters)

	def _inject_request_document_scope(
		self,
		tool_calls: list[dict],
		tool_by_name: dict,
		mcp_context,
		business_id: str,
	) -> None:
		"""
		Push the request's trusted document list into tools that declare list scope.

		The UI/BS boundary often knows filenames before canonical document IDs.
		MCP's document search resolver accepts either value, so CE can preserve
		the user-selected scope without doing a cross-service DB lookup here.
		"""
		document_values=self._request_document_scope_values(mcp_context)
		if not document_values:
			return
		injected_tools=[]
		for call in tool_calls:
			tool=tool_by_name.get(call.get("name"))
			properties=self._tool_input_properties(tool)
			if not properties:
				continue
			args=call.get("args") or {}
			if args.get("document_id") or args.get("document_ids") or args.get("project_id"):
				continue
			if "document_ids" in properties:
				args["document_ids"]=list(document_values)
				call["args"]=args
				injected_tools.append({"name": call.get("name"), "scope_field": "document_ids"})
			elif len(document_values) == 1 and "document_id" in properties:
				args["document_id"]=document_values[0]
				call["args"]=args
				injected_tools.append({"name": call.get("name"), "scope_field": "document_id"})
		if injected_tools:
			logger.info(
				"Injected request document scope into schema-declared tool calls",
				extra={
					"business_id": business_id,
					"document_count": len(document_values),
					"selected_tools": injected_tools,
				},
			)

	@staticmethod
	def _tool_latency_warnings(tool_result_messages: list) -> list[dict]:
		warnings=[]
		for message in tool_result_messages or []:
			payload=MCPClient._parse_tool_result_payload(getattr(message, "content", None))
			if not isinstance(payload, dict):
				continue
			latency_ms=payload.get("latency_ms")
			try:
				latency_ms=int(latency_ms)
			except (TypeError, ValueError):
				continue
			if latency_ms < 8000:
				continue
			tool_name=getattr(message, "name", None) or payload.get("tool") or "tool"
			severity="degraded" if latency_ms >= 25000 else "warning"
			warnings.append({
				"code": "TOOL_EXECUTION_SLOW",
				"message": f"{tool_name} took {latency_ms / 1000:.1f}s to complete",
				"stage": "tool_execution",
				"severity": severity,
			})
		return warnings

	@staticmethod
	def _parse_tool_result_payload(content) -> Optional[dict]:
		if isinstance(content, dict):
			return content
		if not isinstance(content, str):
			return None
		try:
			parsed=json.loads(content)
		except (TypeError, json.JSONDecodeError):
			return None
		return parsed if isinstance(parsed, dict) else None

	async def _execute_selected_tools(self, *, tool_calls: list[dict], tools: list, mcp_context,
									  business_id: str, deadline: float) -> tuple[list, list[dict], list[dict]]:
		execution_timeout=self._bounded_timeout(deadline, self.tool_execution_timeout_seconds, min_required=1.0)
		if tool_calls and execution_timeout is None:
			return [], tool_calls, [self._stage_warning("TOOL_EXECUTION_SKIPPED",
				"Tool execution skipped because the request deadline was nearly exhausted", "tool_execution")]

		tool_result_messages, artifact_warnings, executed_tool_calls=await self._execute_with_artifact_board(
			tool_calls=tool_calls, tools=tools, mcp_context=mcp_context,
			business_id=business_id, deadline=deadline, timeout_override=execution_timeout)
		latency_warnings=self._tool_latency_warnings(tool_result_messages)
		return tool_result_messages, executed_tool_calls, [*artifact_warnings, *latency_warnings]

	async def _maybe_recover_retrieval(self, *, query: str, tool_result_messages: list, tool_calls: list[dict],
									   tools: list, mcp_context, business_id: str, request_filters: dict,
									   active_tools, generic_help_query: bool, deadline: float) -> tuple[list, list[dict], list[dict]]:
		"""Attempt the bounded single-turn retrieval recovery path when selected tools returned no evidence."""
		query_type=getattr(getattr(mcp_context, "context_strategy", None), "query_type", None)
		if (
			not self._are_all_results_empty(tool_result_messages)
			or active_tools
			or generic_help_query
			or query_type == "conversational"
			or not self._looks_document_grounded_query((query or "").lower(), query_type or "unknown")
		):
			return tool_result_messages, tool_calls, []

		retrieval_tool_name=self._resolve_retrieval_tool_name(tools)
		if not retrieval_tool_name:
			return tool_result_messages, tool_calls, [self._stage_warning("RETRIEVAL_RECOVERY_SKIPPED",
				"Retrieval recovery skipped because no retrieval tool was available", "tool_execution")]

		if self._remaining_seconds(deadline) < self.min_recovery_budget_seconds:
			return tool_result_messages, tool_calls, [self._stage_warning("RETRIEVAL_RECOVERY_SKIPPED",
				"Retrieval recovery skipped because the remaining request budget was too small", "tool_execution")]

		recovered_results, recovery_calls, recovery_warnings=await self._attempt_retrieval_recovery(
			original_query=query,
			tools=tools,
			mcp_context=mcp_context,
			called_tool_names={tc.get("name") for tc in tool_calls},
			business_id=business_id,
			request_filters=request_filters,
			deadline=deadline,
			retrieval_tool_name=retrieval_tool_name,
		)
		if recovered_results:
			return recovered_results, recovery_calls, recovery_warnings
		return tool_result_messages, tool_calls, recovery_warnings

	def _postprocess_tool_messages(self, tool_result_messages: list) -> list:
		for postprocessor in self.postprocessors:
			tool_result_messages=postprocessor.process_tool_messages(tool_result_messages)
		return tool_result_messages

	def _tool_metadata_by_name(self, tools: list) -> dict:
		return {
			name: self._tool_metadata(tool)
			for name, tool in {getattr(tool, "name", ""): tool for tool in tools}.items()
			if name
		}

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

	@staticmethod
	def _tool_input_properties(tool) -> set[str]:
		metadata=MCPClient._tool_metadata(tool)
		schema=metadata.get("input_schema") or {}
		properties=schema.get("properties") or {}
		return set(properties.keys())

	@staticmethod
	def _tool_identifiers(tool) -> set[str]:
		metadata=MCPClient._tool_metadata(tool)
		identifiers={
			str(getattr(tool, "name", "") or "").strip(),
			str(metadata.get("slug") or "").strip(),
		}
		return {identifier for identifier in identifiers if identifier}

	@classmethod
	def _available_tools_by_identifier(cls, tools: list) -> dict[str, object]:
		by_identifier: dict[str, object]={}
		for tool in tools:
			for identifier in cls._tool_identifiers(tool):
				by_identifier.setdefault(identifier, tool)
		return by_identifier

	@staticmethod
	def _is_auto_selectable_tool(tool) -> bool:
		metadata=MCPClient._tool_metadata(tool)
		visibility=str(metadata.get("selection_visibility") or "auto_selectable").lower()
		return visibility == "auto_selectable"

	async def _load_tools_with_reconnect(self, *, business_context: BusinessContext, use_cache: bool,
										 deadline: float, discovery_timeout: float,
										 warnings: list[dict]) -> list:
		"""Load tool definitions, resetting a stale persistent MCP session once.

		Streamable HTTP sessions can become stale after an MCP process restart.
		Without a reset, the first post-restart request may hit the discovery
		deadline and degrade into a no-tool LLM answer. A single bounded retry
		preserves the synchronous envelope while making restarts survivable.
		"""
		try:
			return await asyncio.wait_for(
				self.tool_loader.load(business_context, use_cache=use_cache),
				timeout=discovery_timeout,
			)
		except asyncio.TimeoutError:
			retry_timeout=self._bounded_timeout(deadline, discovery_timeout, min_required=0.25)
			if retry_timeout is None:
				raise
			warnings.append({
				"code": "TOOL_DISCOVERY_RETRY",
				"message": "Tool discovery timed out once; reset MCP transport and retried",
				"stage": "tool_discovery",
				"severity": "warning",
			})
			try:
				await self.transport.disconnect()
			except Exception as reset_error:
				logger.warning(
					"MCP transport reset failed before discovery retry",
					extra={"error": str(reset_error), "business_id": business_context.business_id},
				)
				raise
			await self.transport.connect()
			return await asyncio.wait_for(
				self.tool_loader.load(business_context, use_cache=False),
				timeout=retry_timeout,
			)

	async def _execute_with_artifact_board(self, *, tool_calls: list[dict], tools: list, mcp_context,
										   business_id: str, deadline: float,
										   timeout_override: float) -> tuple[list, list[dict], list[dict]]:
		"""
		Execute selected tools while respecting declared artifact dependencies.

		Tools without `requires`/`provides` metadata keep the old one-batch
		parallel execution path. When metadata exists, CE only schedules and
		budgets typed artifacts; MCP still owns tool semantics and execution.
		"""
		warnings: list[dict]=[]
		if not tool_calls:
			return [], warnings, tool_calls

		tool_by_name={getattr(tool, "name", ""): tool for tool in tools}
		has_artifact_metadata=any(
			required_artifacts(self._tool_metadata(tool_by_name.get(call.get("name"))))
			or provided_artifacts(self._tool_metadata(tool_by_name.get(call.get("name"))))
			for call in tool_calls
		)
		if not has_artifact_metadata:
			results=await self.tool_executor.execute(
				tool_calls, tools, config=getattr(mcp_context, "langchain_config", None),
				business_id=business_id, session_id=mcp_context.session_id,
				conversation_id=mcp_context.conversation_id, timeout_override=timeout_override,
				user_id=getattr(mcp_context.request, "user_id", None),
				idempotency_key=self._request_idempotency_key(mcp_context))
			return results, warnings, tool_calls

		# ── Auto-materialization: insert missing provider tools ──────────
		tool_calls, auto_inserted, mat_warnings = self._auto_materialize_missing_providers(
			tool_calls, tools, tool_by_name, mcp_context)
		warnings.extend(mat_warnings)
		if auto_inserted:
			# Refresh lookup after insertion
			tool_by_name = {getattr(tool, "name", ""): tool for tool in tools}

		# Record auto-inserted tools in context strategy trace
		strategy = getattr(mcp_context, "context_strategy", None)
		if strategy and auto_inserted:
			strategy.mark_actual(auto_inserted_tools=list(auto_inserted))

		# Apply result budget hints to auto-inserted calls (main calls already have them)
		if auto_inserted:
			auto_calls = [c for c in tool_calls if c.get("name") in set(auto_inserted)]
			self._apply_result_budget_hints(auto_calls, tools, mcp_context)

		board=ArtifactBoard()
		pending=[]
		for call in tool_calls:
			cloned=dict(call)
			cloned["args"]=dict(call.get("args") or {})
			pending.append(cloned)
		original_order=[call.get("id") for call in pending]
		results_by_id={}
		admissions=[]
		phase_count=0

		while pending:
			ready, deferred=self._partition_ready_tool_calls(pending, tool_by_name, board)
			if not ready:
				warnings.append({"code": "TOOL_ARTIFACT_GRAPH_CYCLE",
					"message": "Tool artifact dependencies could not be ordered; executing remaining tools without artifact ordering",
					"stage": "tool_execution", "severity": "warning"})
				ready, deferred=pending, []

			for call in ready:
				admissions.extend(self._admit_artifacts_into_call(call, tool_by_name.get(call.get("name")), board))

			phase_timeout=self._bounded_timeout(deadline, self.tool_execution_timeout_seconds, min_required=1.0)
			if phase_timeout is None:
				warnings.append({"code": "TOOL_EXECUTION_SKIPPED",
					"message": "A later artifact execution phase was skipped because the request deadline was nearly exhausted",
					"stage": "tool_execution", "severity": "warning"})
				break

			phase_count += 1
			batch_results=await self.tool_executor.execute(
				ready, tools, config=getattr(mcp_context, "langchain_config", None),
				business_id=business_id, session_id=mcp_context.session_id,
				conversation_id=mcp_context.conversation_id, timeout_override=min(timeout_override, phase_timeout),
				user_id=getattr(mcp_context.request, "user_id", None),
				idempotency_key=self._request_idempotency_key(mcp_context))

			for call, message in zip(ready, batch_results):
				call_id=call.get("id")
				if call_id:
					results_by_id[call_id]=message
				tool=tool_by_name.get(call.get("name"))
				metadata=self._tool_metadata(tool)
				for artifact in build_artifacts_from_result(
					tool_name=call.get("name", ""), tool_metadata=metadata,
					result_content=getattr(message, "content", None)):
					board.add(artifact)

			pending=deferred

		self._mark_artifact_trace(mcp_context, board, admissions, phase_count)
		ordered_results=[results_by_id[call_id] for call_id in original_order if call_id in results_by_id]
		return ordered_results, warnings, tool_calls

	def _partition_ready_tool_calls(self, pending: list[dict], tool_by_name: dict, board: ArtifactBoard) -> tuple[
		list[dict], list[dict]]:
		ready=[]
		deferred=[]
		provides_by_call={
			id(call): set(provided_artifacts(self._tool_metadata(tool_by_name.get(call.get("name")))))
			for call in pending
		}
		for call in pending:
			metadata=self._tool_metadata(tool_by_name.get(call.get("name")))
			missing=[artifact_type for artifact_type in required_artifacts(metadata) if not board.has(artifact_type)]
			if not missing:
				ready.append(call)
				continue
			other_pending_can_provide=any(
				artifact_type in provided
				for artifact_type in missing
				for other_id, provided in provides_by_call.items()
				if other_id != id(call)
			)
			if other_pending_can_provide:
				deferred.append(call)
			else:
				# Backward-compatible fallback: if the LLM chose a dependent tool
				# without its provider, let MCP resolvers attempt normal execution.
				ready.append(call)
		return ready, deferred

	def _admit_artifacts_into_call(self, call: dict, tool, board: ArtifactBoard) -> list:
		if not tool:
			return []
		metadata=self._tool_metadata(tool)
		admissions=[]
		for artifact_type in required_artifacts(metadata):
			artifact=board.best(artifact_type)
			if not artifact:
				continue
			contract=accepted_context_contract(metadata, artifact_type)
			admitted, admission=artifact.admit_for(
				consumer_tool=getattr(tool, "name", call.get("name", "")),
				artifact_type=artifact_type,
				contract=contract)
			call.setdefault("args", {})
			call["args"][admission.target_arg]=admitted.payload
			call["args"].setdefault("_artifact_context_meta", {})[artifact_type]={
				"artifact_id": admitted.artifact_id,
				"schema_version": admitted.schema_version,
				"producer_tool": admitted.producer_tool,
				"token_estimate": admitted.token_estimate,
				"truncated": admission.truncated,
			}
			admissions.append(admission)
		return admissions

	def _mark_artifact_trace(self, mcp_context, board: ArtifactBoard, admissions: list, phase_count: int) -> None:
		strategy=getattr(mcp_context, "context_strategy", None)
		if not strategy:
			return
		strategy.mark_actual(
			artifact_count=board.count(),
			artifact_types=board.types(),
			artifact_admission_count=len(admissions),
			artifact_truncation_count=sum(1 for admission in admissions if getattr(admission, "truncated", False)),
			tool_graph_phases=phase_count,
		)
		strategy.actual.tool_artifacts=board.to_trace()[:10]
		strategy.actual.artifact_admissions=[admission.to_trace() for admission in admissions[:10]]

	def _auto_materialize_missing_providers(
		self, tool_calls: list[dict], tools: list, tool_by_name: dict, mcp_context,
	) -> tuple[list[dict], list[str], list[dict]]:
		"""
		Auto-insert safe provider tools when the LLM selects a consumer
		without its required provider.

		Returns (updated_tool_calls, auto_inserted_tool_names, warnings).
		"""
		import uuid

		warnings: list[dict] = []
		auto_inserted: list[str] = []

		if not self.auto_materialization_enabled or self.auto_materialization_max_insertions < 1:
			return tool_calls, auto_inserted, warnings

		max_insertions=self.auto_materialization_max_insertions
		policy=getattr(mcp_context, "policy", None)
		max_tool_calls=getattr(policy, "max_tool_calls", None) if policy else None
		if max_tool_calls:
			remaining_policy_slots=max(0, int(max_tool_calls) - len(tool_calls))
			if remaining_policy_slots <= 0:
				warnings.append({
					"code": "AUTO_MATERIALIZATION_POLICY_CAP",
					"message": "Auto-materialization skipped because max_tool_calls policy has no remaining slots",
					"stage": "tool_execution", "severity": "warning",
				})
				return tool_calls, auto_inserted, warnings
			max_insertions=min(max_insertions, remaining_policy_slots)

		selected_names = {call.get("name") for call in tool_calls}

		# Collect all artifact types already provided by selected tools
		provided_types: set[str] = set()
		for call in tool_calls:
			tool = tool_by_name.get(call.get("name"))
			if tool:
				for art_type in provided_artifacts(self._tool_metadata(tool)):
					provided_types.add(art_type)

		# Collect all artifact types required by selected tools but not provided
		missing_types: set[str] = set()
		for call in tool_calls:
			tool = tool_by_name.get(call.get("name"))
			if tool:
				for art_type in required_artifacts(self._tool_metadata(tool)):
					if art_type not in provided_types:
						missing_types.add(art_type)

		if not missing_types:
			return tool_calls, auto_inserted, warnings

		# Find provider tools from the full available set (not just selected)
		insertions = 0
		for missing_type in sorted(missing_types):
			if insertions >= max_insertions:
				break

			provider = self._find_provider_tool(
				missing_type, tools, exclude_names=selected_names,
				available_artifact_types=provided_types,
			)
			if not provider:
				warnings.append({
					"code": "AUTO_MATERIALIZATION_NO_PROVIDER",
					"message": f"No eligible provider found for required artifact '{missing_type}'",
					"stage": "tool_execution", "severity": "warning",
				})
				continue

			provider_name = getattr(provider, "name", "")
			base_args = self._auto_materialization_base_args(mcp_context, tool_calls, provider)

			auto_call = {
				"name": provider_name,
				"args": dict(base_args),
				"id": str(uuid.uuid4()),
			}
			# Prepend so providers run in the first DAG phase
			tool_calls = [auto_call] + tool_calls
			selected_names.add(provider_name)
			for art_type in provided_artifacts(self._tool_metadata(provider)):
				provided_types.add(art_type)
			auto_inserted.append(provider_name)
			insertions += 1

			logger.info(
				f"Auto-materialized provider tool '{provider_name}' for artifact '{missing_type}'",
				extra={"provider_tool": provider_name, "missing_artifact": missing_type},
			)

		if auto_inserted:
			warnings.append({
				"code": "AUTO_MATERIALIZATION_APPLIED",
				"message": f"Auto-inserted provider tool(s): {auto_inserted}",
				"stage": "tool_execution", "severity": "info",
			})

		return tool_calls, auto_inserted, warnings

	def _auto_materialization_base_args(self, mcp_context, tool_calls: list[dict], provider=None) -> dict:
		"""
		Build generic provider args from request context.

		CE should not know which scope fields matter to a provider. It passes the
		effective query and request filters that already belong to this request;
		MCP tool input resolvers remain responsible for tool-specific fields.
		"""
		request=getattr(mcp_context, "request", None)
		base_args={}
		query=getattr(request, "query", None)
		if query:
			base_args["query"]=query
		else:
			for call in tool_calls:
				query_arg=(call.get("args") or {}).get("query")
				if query_arg:
					base_args["query"]=query_arg
					break
		request_filters=getattr(request, "filters", None) or {}
		if isinstance(request_filters, dict):
			properties=self._tool_input_properties(provider) if provider else set()
			for key, value in request_filters.items():
				if key and value is not None and (not provider or key in properties):
					base_args.setdefault(key, value)
		active_focus=(getattr(mcp_context, "memory", {}) or {}).get("active_focus")
		if isinstance(active_focus, dict) and active_focus.get("focus_type") == "document":
			focused_document=active_focus.get("document_id") or active_focus.get("document_filename")
			if focused_document:
				base_args.setdefault("document_id", focused_document)
		if provider and not base_args.get("document_id") and not base_args.get("document_ids") and not base_args.get("project_id"):
			properties=self._tool_input_properties(provider)
			document_values=self._request_document_scope_values(mcp_context)
			if self._supports_document_list_scope(provider) and document_values:
				base_args["document_ids"]=document_values
			elif "document_id" in properties and len(document_values) == 1:
				base_args["document_id"]=document_values[0]
		return base_args

	@staticmethod
	def _request_document_scope_values(mcp_context) -> list[str]:
		request=getattr(mcp_context, "request", None)
		values=[]
		active_focus=(getattr(mcp_context, "memory", {}) or {}).get("active_focus")
		if isinstance(active_focus, dict) and active_focus.get("focus_type") == "multi_document":
			values.extend(active_focus.get("document_ids") or [])
			values.extend(active_focus.get("document_filenames") or [])
		values.extend(getattr(request, "document_filenames", None) or [])
		normalized=[]
		seen=set()
		for value in values:
			text=str(value or "").strip()
			if not text or text in seen:
				continue
			seen.add(text)
			normalized.append(text)
		return normalized

	def _is_request_multi_document_overview(self, query: str, mcp_context) -> bool:
		document_values=self._request_document_scope_values(mcp_context)
		if len(document_values) <= 1:
			return False
		words=set(re.findall(r"\w+", (query or "").lower()))
		actions={"summarize", "summary", "overview", "explain", "describe"}
		referents={"all", "each", "every", "other", "them", "these", "those", "documents", "docs", "files"}
		has_document_reference=bool(words & referents) or any(word.startswith("doc") for word in words)
		has_overview_action=bool(words & actions)
		has_plural_reference=bool(words & referents)
		return has_document_reference and (has_overview_action or has_plural_reference)

	def _supports_document_list_scope(self, tool) -> bool:
		properties=self._tool_input_properties(tool)
		return "document_ids" in properties

	def _find_provider_tool(
		self, artifact_type: str, tools: list,
		*, exclude_names: set[str], available_artifact_types: set[str],
	):
		"""
		Find the best available tool that provides the given artifact type.

		Only considers tools with declared allowed side_effect values.
		Skips non-auto-selectable tools and already-selected tools.
		"""
		candidates = []
		for tool in tools:
			name = getattr(tool, "name", "")
			if not name or name in exclude_names:
				continue
			metadata = self._tool_metadata(tool)
			visibility = str(metadata.get("selection_visibility") or "auto_selectable").lower()
			if visibility in {"explicit_only", "hidden"}:
				continue
			if artifact_type not in provided_artifacts(metadata):
				continue
			provider_requirements=set(required_artifacts(metadata))
			if not provider_requirements.issubset(available_artifact_types):
				continue
			side_effect = str(metadata.get("side_effect", "") or "").lower()
			if not side_effect or side_effect not in self.auto_materialization_allowed_side_effects:
				continue
			candidates.append(tool)

		if not candidates:
			return None
		# Prefer tools with fewer requirements themselves (simpler = better provider)
		candidates.sort(key=lambda t: len(required_artifacts(self._tool_metadata(t))))
		return candidates[0]

	def _apply_result_budget_hints(self, tool_calls: list[dict], tools: list, mcp_context) -> None:
		"""Push context-plan evidence budgets down to retrieval-style tools when supported."""
		if not tool_calls:
			return
		tool_by_name={getattr(tool, "name", ""): tool for tool in tools}
		strategy=getattr(mcp_context, "context_strategy", None)
		planned=getattr(strategy, "planned", {}) if strategy else {}
		evidence_budget_pct=float(planned.get("evidence_budget_pct", 0.60) or 0.60)
		estimated_evidence_tokens=max(1000, int(48000 * evidence_budget_pct))
		request_budget=self._request_token_budget(mcp_context)
		if request_budget:
			estimated_evidence_tokens=min(estimated_evidence_tokens, max(500, int(request_budget * 0.65)))
		estimated_items=max(1, min(30, estimated_evidence_tokens // 500))

		for call in tool_calls:
			tool=tool_by_name.get(call.get("name"))
			if self._tool_category(tool) not in self.retrieval_tool_categories:
				continue
			args=call.setdefault("args", {})
			metadata=self._tool_metadata(tool)
			input_properties=(metadata.get("input_schema") or {}).get("properties", {})
			if "limit" in input_properties and args.get("limit"):
				try:
					args["limit"]=min(int(args["limit"]), estimated_items)
				except (TypeError, ValueError):
					pass
			elif "max_results" in input_properties and args.get("max_results"):
				try:
					args["max_results"]=min(int(args["max_results"]), estimated_items)
				except (TypeError, ValueError):
					pass
			elif "limit" in input_properties:
				args["limit"]=estimated_items
			elif "max_results" in input_properties:
				args["max_results"]=estimated_items

	@staticmethod
	def _request_token_budget(mcp_context) -> int | None:
		metadata=getattr(getattr(mcp_context, "request", None), "metadata", None) or {}
		value=metadata.get("effective_token_budget") or metadata.get("token_budget")
		try:
			parsed=int(value)
		except (TypeError, ValueError):
			return None
		if parsed <= 0:
			return None
		return parsed

	def _preferred_categories_for_strategy(self, context_strategy) -> list[str]:
		query_type=getattr(context_strategy, "query_type", "unknown") if context_strategy else "unknown"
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

		warnings: list[dict]=[]
		query_type=getattr(context_strategy, "query_type", "unknown") if context_strategy else "unknown"
		query_lower=(query or "").lower()
		selected_names={call.get("name") for call in tool_calls if call.get("name")}

		retrieval_name=self._resolve_retrieval_tool_name(tools)
		if not tool_calls and retrieval_name and self._looks_document_grounded_query(query_lower, query_type):
			tool_calls=[{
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
			selected_names={retrieval_name}

		draft_tool_name="draft_generator" if "draft_generator" in tool_by_name else None
		has_generation_tool=any(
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
			name=call.get("name")
			if not name:
				continue
			tool=tool_by_name.get(name)
			properties=self._tool_input_properties(tool)
			if not properties:
				continue
			args=dict(call.get("args") or {})
			if "query" in properties and not args.get("query"):
				args["query"]=query
			if name == "draft_generator":
				inferred=self._infer_draft_tool_args(query)
				for key, value in inferred.items():
					if key in properties and not args.get(key):
						args[key]=value
				if "context" in properties and not args.get("context"):
					args["context"]=query
			call["args"]=args

	@staticmethod
	def _looks_document_grounded_query(query_lower: str, query_type: str) -> bool:
		if MCPClient._is_capability_help_query(query_lower):
			return False
		if query_type == "conversational":
			return False
		document_markers=(
			"document", "documents", "file", "files", "uploaded",
			"agreement", "contract", "minutes", "email", "emails", "policy",
			"policies", "statement", "statements", "report", "reports",
			"terms", "clause", "clauses", "key dates", "source", "evidence",
		)
		return any(marker in query_lower for marker in document_markers)

	@staticmethod
	def _looks_draft_request(query_lower: str) -> bool:
		draft_markers=("draft", "write", "generate", "prepare", "create", "notice", "letter", "reply", "memo")
		return any(marker in query_lower for marker in draft_markers)

	@staticmethod
	def _is_capability_help_query(query_lower: str) -> bool:
		query_normalized=" ".join(re.sub(r"[^a-z0-9\s]", " ", query_lower or "").split())
		if not query_normalized:
			return False
		generic_queries={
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
		query_lower=(query or "").lower()
		document_type="draft"
		if "notice" in query_lower:
			document_type="notice"
		elif "letter" in query_lower:
			document_type="letter"
		elif "reply" in query_lower:
			document_type="reply"
		elif "memo" in query_lower:
			document_type="memo"
		elif "agreement" in query_lower:
			document_type="agreement"
		return {
			"document_type": document_type,
			"context": query,
			"tone": "formal",
		}

	@staticmethod
	def _ensure_tool_call_ids(tool_calls: list[dict]) -> None:
		for tool_call in tool_calls:
			if not tool_call.get("id"):
				tool_call["id"]=f"call_{uuid.uuid4().hex[:12]}"

	@staticmethod
	def _request_idempotency_key(mcp_context) -> Optional[str]:
		request=getattr(mcp_context, "request", None)
		if not request:
			return None
		direct=getattr(request, "idempotency_key", None)
		if direct:
			return str(direct)
		metadata=getattr(request, "metadata", None) or {}
		value=metadata.get("idempotency_key") if isinstance(metadata, dict) else None
		return str(value) if value else None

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

			original_call = [{"name": retrieval_tool_name, "args": {"query": original_query},
							  "id": str(uuid.uuid4())}]
			tool_by_name={getattr(tool, "name", ""): tool for tool in tools}
			self._inject_request_filters(original_call, tool_by_name, request_filters)
			self._inject_request_document_scope(original_call, tool_by_name, mcp_context, business_id)
			self._apply_result_budget_hints(original_call, tools, mcp_context)
			original_results = await self.tool_executor.execute(
				original_call, tools, config=getattr(mcp_context, "langchain_config", None),
				business_id=business_id, session_id=mcp_context.session_id,
				conversation_id=mcp_context.conversation_id, timeout_override=execution_timeout,
				user_id=getattr(mcp_context.request, "user_id", None),
				idempotency_key=self._request_idempotency_key(mcp_context))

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
			logger.warning("Alternative query generation failed",
						   extra={"business_id": business_id, "error_type": type(e).__name__})
			warnings.append({"code": "RETRIEVAL_RECOVERY_FAILED",
				"message": "Could not generate alternative queries",
				"stage": "tool_execution", "severity": "warning"})
			return [], [], warnings

		if not alternatives:
			return [], [], warnings

		logger.info(f"Retrieval recovery: trying {len(alternatives)} alternative queries",
					extra={"business_id": business_id, **query_log_meta(original_query),
						   **text_list_log_meta("alternative_query", alternatives)})

		# Step 3: Execute the retrieval tool with each alternative in parallel
		execution_timeout=self._bounded_timeout(deadline, self.tool_execution_timeout_seconds,
												min_required=1.0)
		if execution_timeout is None:
			warnings.append({"code": "RETRIEVAL_RECOVERY_SKIPPED",
				"message": "Retrieval recovery skipped before alternative execution because the request deadline was nearly exhausted",
				"stage": "tool_execution", "severity": "warning"})
			return [], [], warnings

			recovery_calls = [
				{"name": retrieval_tool_name, "args": {"query": alt},
				 "id": str(uuid.uuid4())}
				for alt in alternatives
			]
			tool_by_name={getattr(tool, "name", ""): tool for tool in tools}
			self._inject_request_filters(recovery_calls, tool_by_name, request_filters)
			self._inject_request_document_scope(recovery_calls, tool_by_name, mcp_context, business_id)
		self._apply_result_budget_hints(recovery_calls, tools, mcp_context)

		recovery_results = await self.tool_executor.execute(
			recovery_calls, tools, config=getattr(mcp_context, "langchain_config", None),
			business_id=business_id, session_id=mcp_context.session_id,
			conversation_id=mcp_context.conversation_id, timeout_override=execution_timeout,
			user_id=getattr(mcp_context.request, "user_id", None),
			idempotency_key=self._request_idempotency_key(mcp_context))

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
				"message": "Original search returned empty. Found results using an alternative query",
				"stage": "tool_execution", "severity": "info"})

			logger.info("Retrieval recovery succeeded with alternative query",
						extra={"business_id": business_id, **query_log_meta(original_query),
							   **text_log_meta("successful_alternative", alt_query)})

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
