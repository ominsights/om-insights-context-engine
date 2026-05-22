"""
MCP Server tool-stage adapter for Context Engine.

Orchestrates tool discovery, selection, preparation, execution, recovery, and
post-processing via the MCP server. Responsibility-heavy helpers live in
story-named subpackages; this file remains the public coordinator.
"""

import asyncio
import time
from typing import Any, Optional

from context_engine.adapters.mcp_server.protocols import (ToolLoader, ToolSelector, ToolExecutor, PostProcessor,
															 Tracer, MCPTransport, LLMClient, EvidencePlannerProtocol)
from context_engine.adapters.mcp_server.protocols import ToolExecutorProtocol
from context_engine.evidence.models import EvidencePlan
from context_engine.observability.safe_payloads import query_log_meta
from shared_layer.logging import log_operation, StructuredLogger

from .discovery.discovery import ToolDiscovery
from .execution.execution import ToolExecution
from .materialization.materialization import ArtifactMaterialization
from .models import ToolStageResult
from .preparation.preparation import ToolPreparation
from .recovery.retrieval_recovery import RetrievalRecovery
from .selection.selection import ToolSelection

logger = StructuredLogger.get_logger("mcp-client")


class MCPServerToolStageAdapter(ToolExecutorProtocol):
	"""
	CE-facing adapter for tool discovery, selection, and execution through MCP Server.

	Flow:
	1. Load tools via get_available_tools (server filters by domain/tier)
	2. Select and prepare tool calls from active tools or LLM selection
	3. Plan evidence from selected tool contracts and trusted scope
	4. Execute selected/provider tools via execute_tool gateway
	5. Return results for prompt building
	"""

	def __init__(self, *, transport: MCPTransport, language_model_client: LLMClient, tool_loader: ToolLoader,
				 tool_selector: ToolSelector, tool_executor: ToolExecutor,
				 evidence_planner: Optional[EvidencePlannerProtocol] = None,
				 postprocessors: Optional[list[PostProcessor]] = None, tracer: Optional[Tracer] = None,
				 timeout: int = 60, request_deadline_seconds: float = 24.0,
				 tool_discovery_timeout_seconds: float = 3.0, tool_selection_timeout_seconds: float = 8.0,
				 tool_execution_timeout_seconds: float = 18.0, recovery_generation_timeout_seconds: float = 2.0,
				 min_recovery_budget_seconds: float = 5.0,
				 retrieval_tool_categories: Optional[list[str]] = None,
				 retrieval_tool_fallbacks: Optional[list[str]] = None,
				 auto_materialization_enabled: bool = True,
				 auto_materialization_max_insertions: int = 4,
				 auto_materialization_allowed_side_effects: Optional[list[str]] = None, ) -> None:
		self.transport = transport
		self.language_model_client = language_model_client
		self.tool_loader = tool_loader
		self.tool_selector = tool_selector
		self.tool_executor = tool_executor
		self.evidence_planner = evidence_planner
		self.postprocessors = postprocessors or []
		self.tracer = tracer
		self.timeout = timeout
		self.request_deadline_seconds = max(1.0, float(request_deadline_seconds or 24.0))
		self.tool_discovery_timeout_seconds = max(0.5, float(tool_discovery_timeout_seconds or 3.0))
		self.tool_selection_timeout_seconds = max(0.5, float(tool_selection_timeout_seconds or 8.0))
		self.tool_execution_timeout_seconds = max(1.0, float(tool_execution_timeout_seconds or 18.0))
		self.recovery_generation_timeout_seconds = max(0.5, float(recovery_generation_timeout_seconds or 2.0))
		self.min_recovery_budget_seconds = max(0.0, float(min_recovery_budget_seconds or 0.0))
		self.retrieval_tool_categories = {
			c.lower() for c in self._normalize_list(retrieval_tool_categories, default=["search"]) if c
		}
		self.retrieval_tool_fallbacks = [
			name for name in self._normalize_list(retrieval_tool_fallbacks, default=[]) if name
		]
		self.auto_materialization_enabled = bool(auto_materialization_enabled)
		insertions = 4 if auto_materialization_max_insertions is None else auto_materialization_max_insertions
		self.auto_materialization_max_insertions = max(0, int(insertions))
		self.auto_materialization_allowed_side_effects = {
			s.lower() for s in self._normalize_list(auto_materialization_allowed_side_effects, default=["none", "read"]) if s
		}
		self._initialize_delegates()

	def _initialize_delegates(self) -> None:
		"""Create responsibility delegates after shared adapter state is present."""
		self.discovery = ToolDiscovery(self)
		self.selection = ToolSelection(self)
		self.preparation = ToolPreparation(self)
		self.execution = ToolExecution(self)
		self.recovery = RetrievalRecovery(self)
		self.materialization = ArtifactMaterialization(self)
		self._delegate_names = (
			"discovery",
			"selection",
			"preparation",
			"execution",
			"recovery",
			"materialization",
		)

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

	@log_operation(component="MCPServerToolStageAdapter")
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
		4. Plan evidence from selected tools and trusted request scope
		5. Execute selected tools within the remaining deadline
		6. Attempt bounded retrieval recovery only when all results are empty
		7. Post-process results and return the typed stage result
		"""
		trace_span = None
		request = mcp_context.request
		request_values = self._tool_stage_request_values(request)
		business_id = request_values["business_id"]
		query = request_values["query"]
		domain = request_values["domain"]
		tier = request_values["tier"]
		request_filters = request_values["request_filters"]
		active_tools = request_values["active_tools"]
		warnings = []
		policy = getattr(mcp_context, "policy", None)
		deadline = time.monotonic() + self._deadline_seconds_for_policy(policy)

		if self.tracer:
			trace_span = self.tracer.start(
				name="mcp_tool_stage",
				user_id=request.user_id,
				session_id=request.session_id,
				tags=["mcp", "tools"],
				input={**query_log_meta(query), "business_id": business_id, "domain": domain, "tier": tier},
			)

		try:
			async with self.transport:
				context_strategy = getattr(mcp_context, "context_strategy", None)
				tools, early_result = await self.discovery.discover_available_tools(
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

				tool_by_name = {getattr(tool, "name", ""): tool for tool in tools}
				selection_message, tool_calls, generic_help_query, selection_warnings = await self.selection.select_tool_calls(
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

				tool_calls, preparation_warnings = self.preparation.prepare_tool_calls(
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

				evidence_warnings = await self._plan_evidence(
					query=query,
					tool_calls=tool_calls,
					tools=tools,
					mcp_context=mcp_context,
					deadline=deadline,
				)
				warnings.extend(evidence_warnings)

				tool_result_messages, tool_calls, execution_warnings = await self.execution.execute_selected_tools(
					tool_calls=tool_calls,
					tools=tools,
					mcp_context=mcp_context,
					business_id=business_id,
					deadline=deadline,
				)
				warnings.extend(execution_warnings)

				tool_result_messages, tool_calls, recovery_warnings = await self.recovery.maybe_recover_retrieval(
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

				tool_result_messages = self._postprocess_tool_messages(tool_result_messages)

				if trace_span:
					self.tracer.update(output={"tool_calls": tool_calls, "tool_count": len(tools)})

				return ToolStageResult(
					selection_message=selection_message,
					tool_calls=tool_calls,
					tool_result_messages=tool_result_messages,
					tool_metadata_by_name=self._tool_metadata_by_name(tools),
					execution_warnings=warnings,
				)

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
			"domain": getattr(request, "domain", "all"),
			"tier": getattr(request, "tier", "free"),
			"request_filters": getattr(request, "filters", None) or {},
			"active_tools": getattr(request, "active_tools", None),
		}

	@staticmethod
	def _stage_warning(code: str, message: str, stage: str, severity: str = "warning") -> dict:
		return {"code": code, "message": message, "stage": stage, "severity": severity}

	@staticmethod
	def _empty_stage_result(warnings: list[dict]) -> ToolStageResult:
		return ToolStageResult(selection_message=None, tool_calls=[], tool_result_messages=[],
							   execution_warnings=warnings)

	def _postprocess_tool_messages(self, tool_result_messages: list) -> list:
		for postprocessor in self.postprocessors:
			tool_result_messages = postprocessor.process_tool_messages(tool_result_messages)
		return tool_result_messages

	async def _plan_evidence(self, *, query: str, tool_calls: list[dict], tools: list, mcp_context, deadline: float) -> list[dict]:
		if not getattr(self, "evidence_planner", None):
			plan = EvidencePlan(
				status="planner_invalid",
				planning_mode="planner_unavailable",
				warnings=[{
					"code": "EVIDENCE_PLANNER_UNAVAILABLE",
					"message": "Evidence planner was unavailable; CE did not guess evidence",
					"stage": "evidence_planning",
					"severity": "warning",
				}],
				reasons=["Evidence planner was not configured"],
			)
			mcp_context.evidence_plan = plan
			strategy = getattr(mcp_context, "context_strategy", None)
			if strategy:
				strategy.mark_actual(
					evidence_planning_status=plan.status,
					evidence_planning_mode=plan.planning_mode,
					evidence_plan_node_count=0,
					evidence_plan=plan.to_trace(),
				)
			return list(plan.warnings)
		try:
			plan = await self.evidence_planner.plan(
				query=query,
				tool_calls=tool_calls,
				tools=tools,
				mcp_context=mcp_context,
				deadline=deadline,
			)
		except Exception as error:
			logger.warning("Evidence planning failed", extra={"error": str(error)})
			plan = EvidencePlan(
				status="planner_invalid",
				planning_mode="failed_closed",
				warnings=[{
					"code": "EVIDENCE_PLANNER_INVALID",
					"message": "Evidence planning failed validation; CE did not guess evidence",
					"stage": "evidence_planning",
					"severity": "warning",
				}],
				reasons=["Evidence planner raised an unexpected error"],
			)
		mcp_context.evidence_plan = plan
		strategy = getattr(mcp_context, "context_strategy", None)
		if strategy:
			strategy.mark_actual(
				evidence_planning_status=plan.status,
				evidence_planning_mode=plan.planning_mode,
				evidence_plan_node_count=len(plan.nodes),
				evidence_plan=plan.to_trace(),
			)
		return list(plan.warnings or [])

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
		remaining = self._remaining_seconds(deadline)
		if remaining < min_required:
			return None
		return min(float(cap_seconds), remaining)

	def _tool_execution_timeout_seconds_for_policy(self, policy: Any) -> float:
		override = getattr(policy, "tool_execution_timeout_seconds", None) if policy else None
		if override is None:
			return self.tool_execution_timeout_seconds
		try:
			parsed = float(override)
		except (TypeError, ValueError):
			return self.tool_execution_timeout_seconds
		if parsed < 1:
			return self.tool_execution_timeout_seconds
		return min(parsed, 120.0)

	def _deadline_seconds_for_policy(self, policy: Any) -> float:
		override = getattr(policy, "tool_stage_deadline_seconds", None) if policy else None
		if override is None:
			return self.request_deadline_seconds
		try:
			parsed = float(override)
		except (TypeError, ValueError):
			return self.request_deadline_seconds
		if parsed < 1:
			return self.request_deadline_seconds
		return min(parsed, 120.0)

	@staticmethod
	def _tool_metadata(tool) -> dict:
		metadata = getattr(tool, "metadata", None) or {}
		return metadata.get("mcp_tool", {}) or {}

	@staticmethod
	def _tool_category(tool) -> str:
		return str(MCPServerToolStageAdapter._tool_metadata(tool).get("category", "") or "").lower()

	@staticmethod
	def _tool_input_properties(tool) -> set[str]:
		metadata = MCPServerToolStageAdapter._tool_metadata(tool)
		schema = metadata.get("input_schema") or {}
		properties = schema.get("properties") or {}
		return set(properties.keys())

	@staticmethod
	def _tool_identifiers(tool) -> set[str]:
		metadata = MCPServerToolStageAdapter._tool_metadata(tool)
		identifiers = {
			str(getattr(tool, "name", "") or "").strip(),
			str(metadata.get("slug") or "").strip(),
		}
		return {identifier for identifier in identifiers if identifier}

	@classmethod
	def _available_tools_by_identifier(cls, tools: list) -> dict[str, object]:
		by_identifier: dict[str, object] = {}
		for tool in tools:
			for identifier in cls._tool_identifiers(tool):
				by_identifier.setdefault(identifier, tool)
		return by_identifier

	@staticmethod
	def _is_auto_selectable_tool(tool) -> bool:
		metadata = MCPServerToolStageAdapter._tool_metadata(tool)
		visibility = str(metadata.get("selection_visibility") or "auto_selectable").lower()
		return visibility == "auto_selectable"

	@staticmethod
	def _request_idempotency_key(mcp_context) -> Optional[str]:
		request = getattr(mcp_context, "request", None)
		if not request:
			return None
		direct = getattr(request, "idempotency_key", None)
		if direct:
			return str(direct)
		metadata = getattr(request, "metadata", None) or {}
		value = metadata.get("idempotency_key") if isinstance(metadata, dict) else None
		return str(value) if value else None
