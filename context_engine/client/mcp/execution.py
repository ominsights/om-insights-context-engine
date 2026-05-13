"""Tool execution helpers for MCPClient."""

import json
from typing import Optional

from .artifacts import (
	ArtifactBoard,
	accepted_context_contract,
	build_artifacts_from_result,
	provided_artifacts,
	required_artifacts,
)


class ExecutionMixin:
	@staticmethod
	def _tool_latency_warnings(tool_result_messages: list) -> list[dict]:
		warnings = []
		for message in tool_result_messages or []:
			payload = ExecutionMixin._parse_tool_result_payload(getattr(message, "content", None))
			if not isinstance(payload, dict):
				continue
			latency_ms = payload.get("latency_ms")
			try:
				latency_ms = int(latency_ms)
			except (TypeError, ValueError):
				continue
			if latency_ms < 8000:
				continue
			tool_name = getattr(message, "name", None) or payload.get("tool") or "tool"
			severity = "degraded" if latency_ms >= 25000 else "warning"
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
			parsed = json.loads(content)
		except (TypeError, json.JSONDecodeError):
			return None
		return parsed if isinstance(parsed, dict) else None

	async def _execute_selected_tools(self, *, tool_calls: list[dict], tools: list, mcp_context,
									  business_id: str, deadline: float) -> tuple[list, list[dict], list[dict]]:
		execution_timeout = self._bounded_timeout(deadline, self.tool_execution_timeout_seconds, min_required=1.0)
		if tool_calls and execution_timeout is None:
			return [], tool_calls, [self._stage_warning("TOOL_EXECUTION_SKIPPED",
				"Tool execution skipped because the request deadline was nearly exhausted", "tool_execution")]

		tool_result_messages, artifact_warnings, executed_tool_calls = await self._execute_with_artifact_board(
			tool_calls=tool_calls, tools=tools, mcp_context=mcp_context,
			business_id=business_id, deadline=deadline, timeout_override=execution_timeout)
		latency_warnings = self._tool_latency_warnings(tool_result_messages)
		return tool_result_messages, executed_tool_calls, [*artifact_warnings, *latency_warnings]

	async def _execute_with_artifact_board(self, *, tool_calls: list[dict], tools: list, mcp_context,
										   business_id: str, deadline: float,
										   timeout_override: float) -> tuple[list, list[dict], list[dict]]:
		"""
		Execute selected tools while respecting declared artifact dependencies.

		Tools without `requires`/`provides` metadata keep the old one-batch
		parallel execution path. When metadata exists, CE only schedules and
		budgets typed artifacts; MCP still owns tool semantics and execution.
		"""
		warnings: list[dict] = []
		if not tool_calls:
			return [], warnings, tool_calls

		tool_by_name = {getattr(tool, "name", ""): tool for tool in tools}
		has_artifact_metadata = any(
			required_artifacts(self._tool_metadata(tool_by_name.get(call.get("name"))))
			or provided_artifacts(self._tool_metadata(tool_by_name.get(call.get("name"))))
			for call in tool_calls
		)
		if not has_artifact_metadata:
			results = await self.tool_executor.execute(
				tool_calls, tools, config=getattr(mcp_context, "langchain_config", None),
				business_id=business_id, session_id=mcp_context.session_id,
				conversation_id=mcp_context.conversation_id, timeout_override=timeout_override,
				user_id=getattr(mcp_context.request, "user_id", None),
				idempotency_key=self._request_idempotency_key(mcp_context))
			return results, warnings, tool_calls

		# Auto-materialization: insert missing provider tools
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

		board = ArtifactBoard()
		pending = []
		for call in tool_calls:
			cloned = dict(call)
			cloned["args"] = dict(call.get("args") or {})
			pending.append(cloned)
		original_order = [call.get("id") for call in pending]
		results_by_id = {}
		admissions = []
		phase_count = 0

		while pending:
			ready, deferred = self._partition_ready_tool_calls(pending, tool_by_name, board)
			if not ready:
				warnings.append({"code": "TOOL_ARTIFACT_GRAPH_CYCLE",
					"message": "Tool artifact dependencies could not be ordered; executing remaining tools without artifact ordering",
					"stage": "tool_execution", "severity": "warning"})
				ready, deferred = pending, []

			for call in ready:
				admissions.extend(self._admit_artifacts_into_call(call, tool_by_name.get(call.get("name")), board))

			phase_timeout = self._bounded_timeout(deadline, self.tool_execution_timeout_seconds, min_required=1.0)
			if phase_timeout is None:
				warnings.append({"code": "TOOL_EXECUTION_SKIPPED",
					"message": "A later artifact execution phase was skipped because the request deadline was nearly exhausted",
					"stage": "tool_execution", "severity": "warning"})
				break

			phase_count += 1
			batch_results = await self.tool_executor.execute(
				ready, tools, config=getattr(mcp_context, "langchain_config", None),
				business_id=business_id, session_id=mcp_context.session_id,
				conversation_id=mcp_context.conversation_id, timeout_override=min(timeout_override, phase_timeout),
				user_id=getattr(mcp_context.request, "user_id", None),
				idempotency_key=self._request_idempotency_key(mcp_context))

			for call, message in zip(ready, batch_results):
				call_id = call.get("id")
				if call_id:
					results_by_id[call_id] = message
				tool = tool_by_name.get(call.get("name"))
				metadata = self._tool_metadata(tool)
				for artifact in build_artifacts_from_result(
					tool_name=call.get("name", ""), tool_metadata=metadata,
					result_content=getattr(message, "content", None)):
					board.add(artifact)

			pending = deferred

		self._mark_artifact_trace(mcp_context, board, admissions, phase_count)
		ordered_results = [results_by_id[call_id] for call_id in original_order if call_id in results_by_id]
		return ordered_results, warnings, tool_calls

	def _partition_ready_tool_calls(self, pending: list[dict], tool_by_name: dict, board: ArtifactBoard) -> tuple[
		list[dict], list[dict]]:
		ready = []
		deferred = []
		provides_by_call = {
			id(call): set(provided_artifacts(self._tool_metadata(tool_by_name.get(call.get("name")))))
			for call in pending
		}
		for call in pending:
			metadata = self._tool_metadata(tool_by_name.get(call.get("name")))
			missing = [artifact_type for artifact_type in required_artifacts(metadata) if not board.has(artifact_type)]
			if not missing:
				ready.append(call)
				continue
			other_pending_can_provide = any(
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
		metadata = self._tool_metadata(tool)
		admissions = []
		for artifact_type in required_artifacts(metadata):
			artifact = board.best(artifact_type)
			if not artifact:
				continue
			contract = accepted_context_contract(metadata, artifact_type)
			admitted, admission = artifact.admit_for(
				consumer_tool=getattr(tool, "name", call.get("name", "")),
				artifact_type=artifact_type,
				contract=contract)
			call.setdefault("args", {})
			call["args"][admission.target_arg] = admitted.payload
			call["args"].setdefault("_artifact_context_meta", {})[artifact_type] = {
				"artifact_id": admitted.artifact_id,
				"schema_version": admitted.schema_version,
				"producer_tool": admitted.producer_tool,
				"token_estimate": admitted.token_estimate,
				"truncated": admission.truncated,
			}
			admissions.append(admission)
		return admissions

	def _mark_artifact_trace(self, mcp_context, board: ArtifactBoard, admissions: list, phase_count: int) -> None:
		strategy = getattr(mcp_context, "context_strategy", None)
		if not strategy:
			return
		strategy.mark_actual(
			artifact_count=board.count(),
			artifact_types=board.types(),
			artifact_admission_count=len(admissions),
			artifact_truncation_count=sum(1 for admission in admissions if getattr(admission, "truncated", False)),
			tool_graph_phases=phase_count,
		)
		strategy.actual.tool_artifacts = board.to_trace()[:10]
		strategy.actual.artifact_admissions = [admission.to_trace() for admission in admissions[:10]]
