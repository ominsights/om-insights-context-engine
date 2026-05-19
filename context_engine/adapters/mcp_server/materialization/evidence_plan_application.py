"""Apply CE evidence plans to MCP tool calls."""

from __future__ import annotations

import uuid
from typing import Any

from context_engine.adapters.mcp_server.materialization.artifact_contracts import required_artifacts
from context_engine.evidence.models import EvidencePlan


def apply_evidence_plan(
	client,
	tool_calls: list[dict],
	tools: list,
	tool_by_name: dict,
	mcp_context: Any,
) -> tuple[list[dict], list[str], list[dict]]:
	"""Insert planned evidence providers and mark optional consumers."""
	plan: EvidencePlan | None = getattr(mcp_context, "evidence_plan", None)
	if not plan or not plan.nodes:
		return tool_calls, [], []

	warnings: list[dict] = []
	inserted: list[str] = []
	selected_names = {call.get("name") for call in tool_calls}
	provider_calls: list[dict] = []
	for node in plan.nodes:
		provider = tool_by_name.get(node.provider_tool)
		if not provider:
			warnings.append({
				"code": "EVIDENCE_PROVIDER_UNAVAILABLE",
				"message": f"Planned evidence provider '{node.provider_tool}' was not available",
				"stage": "evidence_planning",
				"severity": "warning",
				"provider_tool": node.provider_tool,
			})
			continue
		args = _provider_args_from_node(client, node, provider)
		existing = _find_call(tool_calls, node.provider_tool)
		if existing:
			existing.setdefault("args", {})
			existing["args"].update({key: value for key, value in args.items() if key not in existing["args"]})
			existing.setdefault("_evidence_plan_node_ids", []).append(node.node_id)
			existing.setdefault("_evidence_plan_node_id", node.node_id)
		elif node.provider_tool not in selected_names:
			provider_calls.append({
				"name": node.provider_tool,
				"args": args,
				"id": str(uuid.uuid4()),
				"_evidence_plan_node_id": node.node_id,
				"_evidence_plan_node_ids": [node.node_id],
			})
			inserted.append(node.provider_tool)
			selected_names.add(node.provider_tool)
		_mark_optional_targets(client, tool_calls, tool_by_name, node)

	if provider_calls:
		_record_planned_provider_tools(mcp_context, inserted)
		tool_calls = [*provider_calls, *tool_calls]
		warnings.append({
			"code": "EVIDENCE_PLAN_APPLIED",
			"message": f"Inserted planned evidence provider tool(s): {inserted}",
			"stage": "evidence_planning",
			"severity": "info",
			"provider_tools": inserted,
		})
	return tool_calls, inserted, warnings


def _record_planned_provider_tools(mcp_context: Any, inserted: list[str]) -> None:
	strategy = getattr(mcp_context, "context_strategy", None)
	if not strategy or not inserted:
		return
	existing = list(getattr(strategy.actual, "auto_inserted_tools", []) or [])
	strategy.mark_actual(auto_inserted_tools=list(dict.fromkeys([*existing, *inserted])))


def _provider_args_from_node(client, node, provider) -> dict[str, Any]:
	properties = client._tool_input_properties(provider)
	args: dict[str, Any] = {}
	if "query" in properties:
		args["query"] = node.query
	args.update(node.scope.to_tool_args(properties))
	if "limit" in properties:
		args["limit"] = node.budget.max_items
	if "max_items" in properties:
		args["max_items"] = node.budget.max_items
	if "max_tokens" in properties:
		args["max_tokens"] = node.budget.max_tokens
	return args


def _find_call(tool_calls: list[dict], tool_name: str) -> dict | None:
	for call in tool_calls:
		if call.get("name") == tool_name:
			return call
	return None


def _mark_optional_targets(client, tool_calls: list[dict], tool_by_name: dict, node) -> None:
	for call in tool_calls:
		if call.get("name") not in set(node.target_tools or []):
			continue
		metadata = client._tool_metadata(tool_by_name.get(call.get("name")))
		_record_evidence_requirement(call, node)
		if node.artifact_type in required_artifacts(metadata):
			continue
		call.setdefault("_optional_materialized_artifacts", [])
		if node.artifact_type not in call["_optional_materialized_artifacts"]:
			call["_optional_materialized_artifacts"].append(node.artifact_type)


def _record_evidence_requirement(call: dict, node) -> None:
	requirements = call.setdefault("_evidence_plan_requirements", {})
	artifact_requirements = requirements.setdefault(node.artifact_type, [])
	if any(item.get("node_id") == node.node_id for item in artifact_requirements):
		return
	artifact_requirements.append({
		"node_id": node.node_id,
		"artifact_type": node.artifact_type,
		"required": bool(node.required),
		"min_items": int(node.min_items),
		"requires_citations": bool(node.requires_citations),
		"on_insufficient": node.on_insufficient,
	})
