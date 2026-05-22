"""Tool execution delegate for MCPServerToolStageAdapter."""

import json
from typing import Optional

from langchain_core.messages import ToolMessage

from context_engine.adapters.mcp_server.delegates import ToolStageDelegate
from context_engine.scope import has_concrete_evidence_scope

from ..materialization.artifact_board import (
    ArtifactBoard,
    build_artifacts_from_result,
    build_request_context_artifacts,
    get_path,
)
from ..materialization.artifact_contracts import (
    accepted_context_contract,
    admissible_context_artifacts,
    provided_artifacts,
    required_artifacts,
    required_context_artifacts,
)

_PRECONDITION_BLOCKED_ERROR_CODES = {
    "BUDGET_EXCEEDED",
    "CLARIFICATION_REQUIRED",
    "EVIDENCE_INSUFFICIENT",
    "EVIDENCE_SCOPE_REQUIRED",
    "EVIDENCE_UNAVAILABLE",
    "PLANNER_INVALID",
    "POLICY_BLOCKED",
    "PROVIDER_UNAVAILABLE",
    "SCOPE_REQUIRED",
    "TOOL_REQUIRED_ARTIFACT_MISSING",
}
_LATENCY_THRESHOLDS_MS = {
    "fast": (8000, 12000),
    "standard": (15000, 25000),
    "slow": (25000, 30000),
    "default": (25000, 30000),
}


def _positive_int(value) -> int | None:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _tool_metadata(tool) -> dict:
    metadata = getattr(tool, "metadata", None) or {}
    if isinstance(metadata, dict):
        return metadata.get("mcp_tool", {}) or {}
    return {}


class ToolExecution(ToolStageDelegate):
    async def execute_selected_tools(self, **kwargs) -> tuple[list, list[dict], list[dict]]:
        return await self._execute_selected_tools(**kwargs)

    @staticmethod
    def _tool_latency_warnings(tool_result_messages: list, timeout_classes: dict[str, str] | None = None) -> list[dict]:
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
            tool_name = getattr(message, "name", None) or payload.get("tool") or "tool"
            warning_ms, degraded_ms = ToolExecution._latency_thresholds_for(
                timeout_classes.get(str(tool_name)) if timeout_classes else None
            )
            if latency_ms < warning_ms:
                continue
            severity = "degraded" if latency_ms >= degraded_ms else "warning"
            warnings.append({
                "code": "TOOL_EXECUTION_SLOW",
                "message": f"{tool_name} took {latency_ms / 1000:.1f}s to complete",
                "stage": "tool_execution",
                "severity": severity,
                "tool_name": tool_name,
                "latency_ms": latency_ms,
                "timeout_class": (timeout_classes or {}).get(str(tool_name)),
            })
        return warnings

    @staticmethod
    def _latency_thresholds_for(timeout_class: str | None) -> tuple[int, int]:
        return _LATENCY_THRESHOLDS_MS.get(str(timeout_class or "").strip().lower(), _LATENCY_THRESHOLDS_MS["default"])

    @staticmethod
    def _tool_status_warnings(tool_result_messages: list) -> list[dict]:
        warnings = []
        for message in tool_result_messages or []:
            payload = ToolExecution._parse_tool_result_payload(getattr(message, "content", None))
            if not isinstance(payload, dict):
                continue
            error_code = str(payload.get("error_code") or "").upper()
            if error_code in _PRECONDITION_BLOCKED_ERROR_CODES:
                continue
            status = str(payload.get("status") or "").lower()
            success = payload.get("success")
            if error_code == "TOOL_EXECUTION_TIMEOUT" or status == "timeout":
                tool_name = ToolExecution._tool_name_for_warning(message, payload)
                timeout_seconds = payload.get("timeout_seconds")
                message_text = payload.get("message") or f"{tool_name} timed out during execution"
                warnings.append({
                    "code": "TOOL_EXECUTION_TIMEOUT",
                    "message": str(message_text),
                    "stage": "tool_execution",
                    "severity": "degraded",
                    "tool_name": tool_name,
                    "timeout_seconds": timeout_seconds,
                })
                continue
            if success is False or status in {"error", "failed"}:
                tool_name = ToolExecution._tool_name_for_warning(message, payload)
                warnings.append({
                    "code": error_code or "TOOL_EXECUTION_FAILED",
                    "message": str(payload.get("message") or f"{tool_name} failed during execution"),
                    "stage": "tool_execution",
                    "severity": "degraded",
                    "tool_name": tool_name,
                })
        return warnings

    @staticmethod
    def _tool_name_for_warning(message, payload: dict) -> str:
        return str(getattr(message, "name", None) or payload.get("tool_name") or payload.get("tool") or "tool")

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
        policy = getattr(mcp_context, "policy", None)
        execution_timeout = self._bounded_timeout(
            deadline,
            self._tool_execution_timeout_seconds_for_policy(policy),
            min_required=1.0,
        )
        if tool_calls and execution_timeout is None:
            return [], tool_calls, [self._stage_warning("TOOL_EXECUTION_SKIPPED",
                "Tool execution skipped because the request deadline was nearly exhausted", "tool_execution")]

        tool_result_messages, artifact_warnings, executed_tool_calls = await self._execute_with_artifact_board(
            tool_calls=tool_calls, tools=tools, mcp_context=mcp_context,
            business_id=business_id, deadline=deadline, timeout_override=execution_timeout)
        status_warnings = self._tool_status_warnings(tool_result_messages)
        latency_warnings = self._tool_latency_warnings(
            tool_result_messages,
            timeout_classes=self._timeout_classes_by_tool(tools),
        )
        return tool_result_messages, executed_tool_calls, [*artifact_warnings, *status_warnings, *latency_warnings]

    @staticmethod
    def _timeout_classes_by_tool(tools: list) -> dict[str, str]:
        timeout_classes: dict[str, str] = {}
        for tool in tools or []:
            name = str(getattr(tool, "name", "") or "").strip()
            if not name:
                continue
            metadata = getattr(tool, "metadata", None)
            if isinstance(metadata, dict):
                timeout_class = metadata.get("timeout_class")
            else:
                timeout_class = getattr(tool, "timeout_class", None)
            if timeout_class:
                timeout_classes[name] = str(timeout_class)
        return timeout_classes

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

        # Evidence plan application: CE decides evidence; MCP executes providers.
        tool_calls, evidence_inserted, evidence_warnings = self._apply_evidence_plan(
            tool_calls, tools, tool_by_name, mcp_context)
        warnings.extend(evidence_warnings)
        if evidence_inserted:
            tool_by_name = {getattr(tool, "name", ""): tool for tool in tools}
            strategy = getattr(mcp_context, "context_strategy", None)
            if strategy:
                existing = list(getattr(strategy.actual, "auto_inserted_tools", []) or [])
                strategy.mark_actual(auto_inserted_tools=list(dict.fromkeys([*existing, *evidence_inserted])))

        # Auto-materialization remains for non-evidence artifact contracts.
        tool_calls, auto_inserted, mat_warnings = self._auto_materialize_missing_providers(
            tool_calls, tools, tool_by_name, mcp_context)
        warnings.extend(mat_warnings)
        if auto_inserted:
            # Refresh lookup after insertion
            tool_by_name = {getattr(tool, "name", ""): tool for tool in tools}

        # Record auto-inserted tools in context strategy trace
        strategy = getattr(mcp_context, "context_strategy", None)
        if strategy and auto_inserted:
            existing = list(getattr(strategy.actual, "auto_inserted_tools", []) or [])
            strategy.mark_actual(auto_inserted_tools=list(dict.fromkeys([*existing, *auto_inserted])))

        # Apply result budget hints to auto-inserted calls (main calls already have them)
        if auto_inserted:
            auto_calls = [c for c in tool_calls if c.get("name") in set(auto_inserted)]
            self._apply_result_budget_hints(auto_calls, tools, mcp_context)

        self._apply_declared_artifact_requirements(tool_calls, tool_by_name)

        board = ArtifactBoard()
        for artifact in build_request_context_artifacts(
            request=getattr(mcp_context, "request", None),
            tool_calls=tool_calls,
            tool_by_name=tool_by_name,
        ):
            board.add(artifact)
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
                if self._has_required_dependency_cycle(deferred, tool_by_name, board):
                    warnings.append({
                        "code": "TOOL_ARTIFACT_GRAPH_CYCLE",
                        "message": (
                            "Tool artifact dependencies could not be ordered because required artifacts "
                            "formed a cycle; affected tools were blocked instead of executing without inputs"
                        ),
                        "stage": "tool_execution",
                        "severity": "warning",
                        "tool_names": [call.get("name") for call in deferred if call.get("name")],
                    })
                blocked, deferred = self._pop_unsatisfied_required_calls(deferred, tool_by_name, board)
                for call, missing in blocked:
                    error_code, blocked_message = self._required_artifact_block_response(missing, mcp_context, call)
                    call_id = call.get("id")
                    if call_id:
                        results_by_id[call_id] = self._blocked_tool_message(
                            call,
                            missing,
                            error_code=error_code,
                            message=blocked_message,
                        )
                    self._record_blocked_tool(mcp_context, call, "missing_required_artifact")
                    warnings.append({
                        "code": error_code,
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

            policy = getattr(mcp_context, "policy", None)
            phase_timeout = self._bounded_timeout(
                deadline,
                self._tool_execution_timeout_seconds_for_policy(policy),
                min_required=1.0,
            )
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
                *self._hard_required_artifacts(metadata),
                *(call.get("_optional_materialized_artifacts") or []),
            ]
            missing = [artifact_type for artifact_type in wait_for if not self._artifact_satisfies_wait(call, artifact_type, board)]
            if not missing:
                ready.append(call)
                continue
            required_missing = [
                artifact_type for artifact_type in self._hard_required_artifacts(metadata)
                if not self._artifact_satisfies_wait(call, artifact_type, board)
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

    def _has_required_dependency_cycle(self, pending: list[dict], tool_by_name: dict, board: ArtifactBoard) -> bool:
        if not pending:
            return False
        provider_types_by_call = {
            id(call): set(provided_artifacts(self._tool_metadata(tool_by_name.get(call.get("name")))))
            for call in pending
        }
        for call in pending:
            metadata = self._tool_metadata(tool_by_name.get(call.get("name")))
            missing_required = [
                artifact_type
                for artifact_type in self._hard_required_artifacts(metadata)
                if not self._artifact_satisfies_wait(call, artifact_type, board)
            ]
            if not missing_required:
                return False
            for artifact_type in missing_required:
                if not any(
                    artifact_type in provided
                    for other_id, provided in provider_types_by_call.items()
                    if other_id != id(call)
                ):
                    return False
        return True

    def _pop_unsatisfied_required_calls(self, pending: list[dict], tool_by_name: dict, board: ArtifactBoard) -> tuple[list[tuple[dict, list[str]]], list[dict]]:
        blocked: list[tuple[dict, list[str]]] = []
        remaining: list[dict] = []
        for call in pending:
            metadata = self._tool_metadata(tool_by_name.get(call.get("name")))
            missing = []
            insufficient = []
            for artifact_type in self._hard_required_artifacts(metadata):
                if not board.has(artifact_type):
                    missing.append(artifact_type)
                    continue
                if not self._artifact_meets_min_items(call, artifact_type, board):
                    missing.append(artifact_type)
                    insufficient.append(artifact_type)
            if insufficient:
                call["_insufficient_required_artifacts"] = insufficient
            if missing:
                blocked.append((call, missing))
            else:
                remaining.append(call)
        return blocked, remaining

    @staticmethod
    def _required_artifact_block_response(missing: list[str], mcp_context, call: dict | None = None) -> tuple[str, str]:
        if call and set(call.get("_insufficient_required_artifacts") or []) & set(missing):
            if "evidence_chunks" not in missing:
                return (
                    "ARTIFACT_INSUFFICIENT",
                    "This tool requires a richer upstream artifact than the provider produced.",
                )
            return (
                "EVIDENCE_INSUFFICIENT",
                "This tool requires more evidence than the selected scope produced.",
            )
        plan = getattr(mcp_context, "evidence_plan", None)
        if "evidence_chunks" in missing and plan and getattr(plan, "status", None) in {
            "scope_required",
            "clarification_required",
            "evidence_unavailable",
            "provider_unavailable",
            "planner_invalid",
            "policy_blocked",
            "budget_exceeded",
        }:
            return (
                str(getattr(plan, "status", "evidence_unavailable")).upper(),
                "This tool requires evidence, but CE could not produce a valid evidence plan for the selected scope.",
            )
        return "TOOL_REQUIRED_ARTIFACT_MISSING", "This tool was blocked because required context or artifacts were unavailable."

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
            requirement = self._artifact_requirement(call, artifact_type)
            if requirement:
                call["args"]["_artifact_context_meta"][artifact_type]["sufficiency"] = {
                    "min_items": requirement["min_items"],
                    "requires_citations": requirement["requires_citations"],
                    "on_insufficient": requirement["on_insufficient"],
                    "sufficient": self._artifact_meets_min_items(call, artifact_type, board),
                }
            admissions.append(admission)
        return admissions

    def _artifact_satisfies_wait(self, call: dict, artifact_type: str, board: ArtifactBoard) -> bool:
        if not board.has(artifact_type):
            return False
        if self._artifact_meets_min_items(call, artifact_type, board):
            return True
        requirement = self._artifact_requirement(call, artifact_type)
        return bool(requirement and requirement["on_insufficient"] == "degrade")

    def _artifact_meets_min_items(self, call: dict, artifact_type: str, board: ArtifactBoard) -> bool:
        requirement = self._artifact_requirement(call, artifact_type)
        if not requirement:
            return True
        artifact = board.best(artifact_type)
        if not artifact:
            return False
        item_count_path = requirement.get("item_count_path")
        if item_count_path:
            value = get_path(artifact.payload, str(item_count_path))
            if isinstance(value, list):
                item_count = len(value)
            elif isinstance(value, dict):
                item_count = len(value)
            else:
                item_count = 0
        else:
            item_count = artifact.item_count()
        return item_count is None or item_count >= requirement["min_items"]

    @staticmethod
    def _artifact_requirement(call: dict, artifact_type: str) -> dict | None:
        requirements = list(((call.get("_evidence_plan_requirements") or {}).get(artifact_type) or []))
        declared = (call.get("_artifact_context_requirements") or {}).get(artifact_type)
        if declared:
            requirements.append(declared)
        if not requirements:
            return None
        rank = {"degrade": 0, "clarify": 1, "block": 2}
        on_insufficient = max(
            (str(item.get("on_insufficient") or "degrade") for item in requirements),
            key=lambda value: rank.get(value, 0),
            default="degrade",
        )
        return {
            "min_items": max(int(item.get("min_items") or 0) for item in requirements),
            "requires_citations": any(bool(item.get("requires_citations")) for item in requirements),
            "on_insufficient": on_insufficient if on_insufficient in rank else "degrade",
            "item_count_path": next(
                (item.get("item_count_path") for item in requirements if item.get("item_count_path")),
                None,
            ),
        }

    @staticmethod
    def _hard_required_artifacts(metadata: dict) -> list[str]:
        """Return tool-produced and request-scoped context artifacts that must exist before execution."""
        return list(dict.fromkeys([*required_artifacts(metadata), *required_context_artifacts(metadata)]))

    @staticmethod
    def _apply_declared_artifact_requirements(tool_calls: list[dict], tool_by_name: dict) -> None:
        """Attach generic sufficiency requirements declared in tool input contracts."""
        for call in tool_calls:
            tool = tool_by_name.get(call.get("name"))
            metadata = _tool_metadata(tool)
            requirements: dict[str, dict] = {}
            for artifact_type in admissible_context_artifacts(metadata):
                contract = accepted_context_contract(metadata, artifact_type)
                min_items = _positive_int(contract.get("min_items"))
                on_insufficient = str(contract.get("on_insufficient") or "degrade").strip().lower()
                requires_citations = bool(contract.get("requires_citations", False))
                if not min_items and on_insufficient == "degrade" and not requires_citations:
                    continue
                requirements[artifact_type] = {
                    "min_items": min_items or 0,
                    "requires_citations": requires_citations,
                    "on_insufficient": on_insufficient if on_insufficient in {"degrade", "clarify", "block"} else "degrade",
                    "item_count_path": contract.get("item_count_path"),
                }
            if requirements:
                call["_artifact_context_requirements"] = requirements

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
