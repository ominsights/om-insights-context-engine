"""Tool execution delegate for MCPServerToolStageAdapter."""

import json
from typing import Optional

from langchain_core.messages import ToolMessage

from context_engine.adapters.mcp_server.delegates import ToolStageDelegate
from context_engine.scope import has_concrete_evidence_scope

from ..materialization.artifact_board import ArtifactBoard, build_artifacts_from_result
from ..materialization.artifact_contracts import (
    accepted_context_contract,
    admissible_context_artifacts,
    provided_artifacts,
    required_artifacts,
)


class ToolExecution(ToolStageDelegate):
    async def execute_selected_tools(self, **kwargs) -> tuple[list, list[dict], list[dict]]:
        return await self._execute_selected_tools(**kwargs)

    @staticmethod
    def _tool_latency_warnings(tool_result_messages: list) -> list[dict]:
        warnings = []
        for message in tool_result_messages or []:
            payload = ToolExecution._parse_tool_result_payload(getattr(message, "content", None))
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
            or admissible_context_artifacts(self._tool_metadata(tool_by_name.get(call.get("name"))))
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
        original_order = [call.get("id") for call in tool_calls]
        results_by_id = {}
        for call in tool_calls:
            blocked_reason = self._evidence_provider_block_reason(call, tool_by_name, mcp_context)
            if blocked_reason:
                call_id = call.get("id")
                if call_id:
                    results_by_id[call_id] = self._blocked_tool_message(
                        call,
                        [blocked_reason],
                        error_code="EVIDENCE_SCOPE_REQUIRED",
                        message="This tool requires a selected document or project scope before it can use document evidence.",
                    )
                self._record_blocked_tool(mcp_context, call, blocked_reason)
                warnings.append({
                    "code": "EVIDENCE_SCOPE_REQUIRED",
                    "message": "Document retrieval was blocked because no document or project scope was selected",
                    "stage": "tool_execution",
                    "severity": "warning",
                    "tool_name": call.get("name"),
                })
                continue
            cloned = dict(call)
            cloned["args"] = dict(call.get("args") or {})
            pending.append(cloned)
        admissions = []
        phase_count = 0

        while pending:
            ready, deferred = self._partition_ready_tool_calls(pending, tool_by_name, board)
            if not ready:
                blocked, deferred = self._pop_unsatisfied_required_calls(deferred, tool_by_name, board)
                for call, missing in blocked:
                    call_id = call.get("id")
                    if call_id:
                        results_by_id[call_id] = self._blocked_tool_message(
                            call,
                            missing,
                            error_code="TOOL_REQUIRED_ARTIFACT_MISSING",
                            message="This tool was blocked because required evidence was unavailable.",
                        )
                    self._record_blocked_tool(mcp_context, call, "missing_required_artifact")
                    warnings.append({
                        "code": "TOOL_REQUIRED_ARTIFACT_MISSING",
                        "message": f"Tool '{call.get('name')}' was blocked because required evidence was unavailable",
                        "stage": "tool_execution",
                        "severity": "warning",
                        "tool_name": call.get("name"),
                        "missing_artifacts": missing,
                    })
                if blocked and not deferred:
                    break
                if blocked:
                    pending = deferred
                    continue
                warnings.append({
                    "code": "TOOL_ARTIFACT_GRAPH_CYCLE",
                    "message": "Tool artifact dependencies could not be ordered; executing remaining tools without artifact ordering",
                    "stage": "tool_execution",
                    "severity": "warning",
                })
                ready, deferred = pending, []

            for call in ready:
                admissions.extend(self._admit_artifacts_into_call(call, tool_by_name.get(call.get("name")), board))

            phase_timeout = self._bounded_timeout(deadline, self.tool_execution_timeout_seconds, min_required=1.0)
            if phase_timeout is None:
                warnings.append({
                    "code": "TOOL_EXECUTION_SKIPPED",
                    "message": "A later artifact execution phase was skipped because the request deadline was nearly exhausted",
                    "stage": "tool_execution",
                    "severity": "warning",
                })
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
            wait_for = [
                *required_artifacts(metadata),
                *(call.get("_optional_materialized_artifacts") or []),
            ]
            missing = [artifact_type for artifact_type in wait_for if not board.has(artifact_type)]
            if not missing:
                ready.append(call)
                continue
            required_missing = [
                artifact_type for artifact_type in required_artifacts(metadata)
                if not board.has(artifact_type)
            ]
            other_pending_can_provide = any(
                artifact_type in provided
                for artifact_type in missing
                for other_id, provided in provides_by_call.items()
                if other_id != id(call)
            )
            if other_pending_can_provide:
                deferred.append(call)
            elif required_missing:
                deferred.append(call)
            else:
                # Optional context can be absent; hard requirements are blocked above.
                ready.append(call)
        return ready, deferred

    def _pop_unsatisfied_required_calls(self, pending: list[dict], tool_by_name: dict, board: ArtifactBoard) -> tuple[list[tuple[dict, list[str]]], list[dict]]:
        blocked: list[tuple[dict, list[str]]] = []
        remaining: list[dict] = []
        for call in pending:
            metadata = self._tool_metadata(tool_by_name.get(call.get("name")))
            missing = [
                artifact_type for artifact_type in required_artifacts(metadata)
                if not board.has(artifact_type)
            ]
            if missing:
                blocked.append((call, missing))
            else:
                remaining.append(call)
        return blocked, remaining

    def _evidence_provider_block_reason(self, call: dict, tool_by_name: dict, mcp_context) -> str | None:
        metadata = self._tool_metadata(tool_by_name.get(call.get("name")))
        if "evidence_chunks" not in provided_artifacts(metadata):
            return None
        if has_concrete_evidence_scope(getattr(mcp_context, "request", None), mcp_context):
            return None
        return "missing_evidence_scope"

    @staticmethod
    def _blocked_tool_message(
        call: dict,
        missing_artifacts: list[str],
        *,
        error_code: str,
        message: str,
    ) -> ToolMessage:
        content = json.dumps({
            "success": False,
            "status": "failed",
            "error_code": error_code,
            "message": message,
            "missing_artifacts": missing_artifacts,
        })
        return ToolMessage(content=content, tool_call_id=call.get("id") or "", name=call.get("name"))

    @staticmethod
    def _record_blocked_tool(mcp_context, call: dict, reason: str) -> None:
        strategy = getattr(mcp_context, "context_strategy", None)
        actual = getattr(strategy, "actual", None)
        if not strategy or not actual:
            return
        name = str(call.get("name") or "").strip()
        if not name:
            return
        blocked = list(getattr(actual, "blocked_tools", []) or [])
        reasons = list(getattr(actual, "blocked_tool_reasons", []) or [])
        if name not in blocked:
            blocked.append(name)
            reasons.append({"tool": name, "reason": reason})
        strategy.mark_actual(blocked_tools=blocked, blocked_tool_reasons=reasons)

    def _admit_artifacts_into_call(self, call: dict, tool, board: ArtifactBoard) -> list:
        if not tool:
            return []
        metadata = self._tool_metadata(tool)
        admissions = []
        for artifact_type in admissible_context_artifacts(metadata):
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
