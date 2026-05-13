"""Tool-call preparation helpers for MCPClient.

These helpers keep the MCP client coordinator readable while preserving the
historical preparation order before tool execution.
"""

import json
import uuid

from shared_layer.logging import StructuredLogger

from .artifacts import provided_artifacts

logger = StructuredLogger.get_logger("mcp-client")


def prepare_tool_calls(
	client,
	*,
	query: str,
	tool_calls: list[dict],
	tools: list,
	tool_by_name: dict,
	active_tools,
	request_filters: dict,
	policy,
	context_strategy,
	mcp_context,
	business_id: str,
) -> tuple[list[dict], list[dict]]:
	"""Normalize selected calls before execution while preserving operation order."""
	tool_calls = list(tool_calls or [])
	tool_calls, warnings = client._apply_selection_safety_net(
		query=query,
		tool_calls=tool_calls,
		tools=tools,
		tool_by_name=tool_by_name,
		active_tools=active_tools,
		context_strategy=context_strategy,
	)
	client._ensure_tool_call_ids(tool_calls)
	client._hydrate_tool_call_args(query, tool_calls, tool_by_name)
	tool_calls = client._dedupe_identical_tool_calls(tool_calls, business_id)
	tool_calls = client._collapse_duplicate_read_only_calls(tool_calls, tool_by_name, active_tools, business_id)
	tool_calls = client._prefer_evidence_provider_for_multi_document_overview(
		query, tool_calls, tools, active_tools, mcp_context, business_id
	)
	client._log_selected_tools(tool_calls, active_tools, request_filters, business_id)
	tool_calls = client._cap_tool_calls_by_policy(tool_calls, policy, business_id)
	client._inject_request_filters(tool_calls, tool_by_name, request_filters)
	client._inject_request_document_scope(tool_calls, tool_by_name, mcp_context, business_id)
	client._apply_result_budget_hints(tool_calls, tools, mcp_context)
	return tool_calls, warnings


def dedupe_identical_tool_calls(tool_calls: list[dict], business_id: str) -> list[dict]:
	if len(tool_calls) <= 1:
		return tool_calls
	seen = set()
	deduped = []
	for tc in tool_calls:
		key = (tc.get("name"), json.dumps(tc.get("args", {}), sort_keys=True))
		if key not in seen:
			seen.add(key)
			deduped.append(tc)
	if len(deduped) < len(tool_calls):
		logger.info(
			f"Deduped tool calls: {len(tool_calls)} -> {len(deduped)}",
			extra={
				"business_id": business_id,
				"original": [tc.get("name") for tc in tool_calls],
				"deduped": [tc.get("name") for tc in deduped],
			},
		)
	return deduped


def collapse_duplicate_read_only_calls(
	client,
	tool_calls: list[dict],
	tool_by_name: dict,
	active_tools,
	business_id: str,
) -> list[dict]:
	if len(tool_calls) <= 1:
		return tool_calls
	seen_names = set()
	deduped_by_name = []
	collapsed = False
	for tc in tool_calls:
		name = tc.get("name")
		tool = tool_by_name.get(name)
		metadata = client._tool_metadata(tool)
		side_effect = str(metadata.get("side_effect", "") or "read").lower()
		allow_multi_select = bool(metadata.get("allow_multi_select", False))
		if not active_tools and side_effect == "read" and not allow_multi_select:
			if name in seen_names:
				collapsed = True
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


def prefer_evidence_provider_for_multi_document_overview(
	client,
	query: str,
	tool_calls: list[dict],
	tools: list,
	active_tools,
	mcp_context,
	business_id: str,
) -> list[dict]:
	if active_tools or not tool_calls:
		return tool_calls
	if not client._is_request_multi_document_overview(query, mcp_context):
		return tool_calls
	provider = client._find_scoped_evidence_provider_tool(tools)
	if not provider:
		return tool_calls
	provider_name = getattr(provider, "name", "")
	if [call.get("name") for call in tool_calls] == [provider_name]:
		return tool_calls
	logger.info(
		"Using scoped evidence provider only for multi-document overview",
		extra={
			"business_id": business_id,
			"provider_tool": provider_name,
			"original_tools": [call.get("name") for call in tool_calls],
			"document_count": len(client._request_document_scope_values(mcp_context)),
		},
	)
	return [{"name": provider_name, "args": {"query": query}, "id": str(uuid.uuid4())}]


def find_scoped_evidence_provider_tool(client, tools: list):
	"""Select a list-scoped evidence provider from tool metadata, not tool names."""
	candidates = []
	for index, tool in enumerate(tools or []):
		name = getattr(tool, "name", "")
		if not name or not client._is_auto_selectable_tool(tool):
			continue
		if not client._supports_document_list_scope(tool):
			continue
		metadata = client._tool_metadata(tool)
		side_effect = str(metadata.get("side_effect", "") or "read").lower()
		if side_effect not in {"", "none", "read"}:
			continue
		provides = set(provided_artifacts(metadata))
		contract_role = str(metadata.get("contract_role") or "").lower()
		category = client._tool_category(tool)
		is_evidence_provider = (
			"evidence_chunks" in provides
			or contract_role in {"evidence_provider", "evidence-producer", "producer"}
			or category in client.retrieval_tool_categories
		)
		if not is_evidence_provider:
			continue
		score = 0
		if "evidence_chunks" in provides:
			score -= 3
		if contract_role in {"evidence_provider", "evidence-producer"}:
			score -= 2
		if category in client.retrieval_tool_categories:
			score -= 1
		candidates.append((score, index, tool))
	if not candidates:
		return None
	candidates.sort(key=lambda item: (item[0], item[1]))
	return candidates[0][2]


def log_selected_tools(tool_calls: list[dict], active_tools, request_filters: dict, business_id: str) -> None:
	logger.info(
		"Tools selected",
		extra={
			"business_id": business_id,
			"selected_count": len(tool_calls),
			"selected_tools": [tc.get("name") for tc in tool_calls] if tool_calls else [],
			"selection_mode": "active_tools" if active_tools else "llm",
			"has_filters": bool(request_filters),
		},
	)


def cap_tool_calls_by_policy(tool_calls: list[dict], policy, business_id: str) -> list[dict]:
	if not policy or not tool_calls:
		return tool_calls
	max_calls = policy.max_tool_calls
	if len(tool_calls) > max_calls:
		logger.info(
			f"Policy capping tool calls: {len(tool_calls)} -> {max_calls}",
			extra={"business_id": business_id},
		)
		return tool_calls[:max_calls]
	return tool_calls


def inject_request_filters(client, tool_calls: list[dict], tool_by_name: dict, request_filters: dict) -> None:
	"""Push request-level filters such as document_id/project_id into MCP tool args."""
	if not request_filters:
		return
	for tc in tool_calls:
		tool = tool_by_name.get(tc.get("name"))
		properties = client._tool_input_properties(tool)
		if not properties:
			continue
		declared_filters = {key: value for key, value in request_filters.items() if key in properties}
		if not declared_filters:
			continue
		if tc.get("args") is None:
			tc["args"] = {}
		tc["args"].update(declared_filters)


def inject_request_document_scope(
	client,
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
	document_values = client._request_document_scope_values(mcp_context)
	if not document_values:
		return
	injected_tools = []
	for call in tool_calls:
		tool = tool_by_name.get(call.get("name"))
		properties = client._tool_input_properties(tool)
		if not properties:
			continue
		args = call.get("args") or {}
		if args.get("document_id") or args.get("document_ids") or args.get("project_id"):
			continue
		if "document_ids" in properties:
			args["document_ids"] = list(document_values)
			call["args"] = args
			injected_tools.append({"name": call.get("name"), "scope_field": "document_ids"})
		elif len(document_values) == 1 and "document_id" in properties:
			args["document_id"] = document_values[0]
			call["args"] = args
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


def apply_result_budget_hints(client, tool_calls: list[dict], tools: list, mcp_context) -> None:
	"""Push context-plan evidence budgets down to retrieval-style tools when supported."""
	if not tool_calls:
		return
	tool_by_name = {getattr(tool, "name", ""): tool for tool in tools}
	strategy = getattr(mcp_context, "context_strategy", None)
	planned = getattr(strategy, "planned", {}) if strategy else {}
	evidence_budget_pct = float(planned.get("evidence_budget_pct", 0.60) or 0.60)
	estimated_evidence_tokens = max(1000, int(48000 * evidence_budget_pct))
	request_budget = request_token_budget(mcp_context)
	if request_budget:
		estimated_evidence_tokens = min(estimated_evidence_tokens, max(500, int(request_budget * 0.65)))
	estimated_items = max(1, min(30, estimated_evidence_tokens // 500))

	for call in tool_calls:
		tool = tool_by_name.get(call.get("name"))
		if client._tool_category(tool) not in client.retrieval_tool_categories:
			continue
		args = call.setdefault("args", {})
		metadata = client._tool_metadata(tool)
		input_properties = (metadata.get("input_schema") or {}).get("properties", {})
		if "limit" in input_properties and args.get("limit"):
			try:
				args["limit"] = min(int(args["limit"]), estimated_items)
			except (TypeError, ValueError):
				pass
		elif "max_results" in input_properties and args.get("max_results"):
			try:
				args["max_results"] = min(int(args["max_results"]), estimated_items)
			except (TypeError, ValueError):
				pass
		elif "limit" in input_properties:
			args["limit"] = estimated_items
		elif "max_results" in input_properties:
			args["max_results"] = estimated_items


def request_token_budget(mcp_context) -> int | None:
	metadata = getattr(getattr(mcp_context, "request", None), "metadata", None) or {}
	value = metadata.get("effective_token_budget") or metadata.get("token_budget")
	try:
		parsed = int(value)
	except (TypeError, ValueError):
		return None
	if parsed <= 0:
		return None
	return parsed


class PreparationMixin:
	def _prepare_tool_calls(self, *, query: str, tool_calls: list[dict], tools: list, tool_by_name: dict,
							active_tools, request_filters: dict, policy, context_strategy, mcp_context,
							business_id: str) -> tuple[list[dict], list[dict]]:
		return prepare_tool_calls(
			self,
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

	def _dedupe_identical_tool_calls(self, tool_calls: list[dict], business_id: str) -> list[dict]:
		return dedupe_identical_tool_calls(tool_calls, business_id)

	def _collapse_duplicate_read_only_calls(self, tool_calls: list[dict], tool_by_name: dict,
										   active_tools, business_id: str) -> list[dict]:
		return collapse_duplicate_read_only_calls(
			self, tool_calls, tool_by_name, active_tools, business_id
		)

	def _prefer_evidence_provider_for_multi_document_overview(
		self,
		query: str,
		tool_calls: list[dict],
		tools: list,
		active_tools,
		mcp_context,
		business_id: str,
	) -> list[dict]:
		return prefer_evidence_provider_for_multi_document_overview(
			self, query, tool_calls, tools, active_tools, mcp_context, business_id
		)

	def _find_scoped_evidence_provider_tool(self, tools: list):
		return find_scoped_evidence_provider_tool(self, tools)

	@staticmethod
	def _log_selected_tools(tool_calls: list[dict], active_tools, request_filters: dict, business_id: str) -> None:
		log_selected_tools(tool_calls, active_tools, request_filters, business_id)

	@staticmethod
	def _cap_tool_calls_by_policy(tool_calls: list[dict], policy, business_id: str) -> list[dict]:
		return cap_tool_calls_by_policy(tool_calls, policy, business_id)

	def _inject_request_filters(self, tool_calls: list[dict], tool_by_name: dict, request_filters: dict) -> None:
		inject_request_filters(self, tool_calls, tool_by_name, request_filters)

	def _inject_request_document_scope(
		self,
		tool_calls: list[dict],
		tool_by_name: dict,
		mcp_context,
		business_id: str,
	) -> None:
		inject_request_document_scope(self, tool_calls, tool_by_name, mcp_context, business_id)

	def _apply_result_budget_hints(self, tool_calls: list[dict], tools: list, mcp_context) -> None:
		apply_result_budget_hints(self, tool_calls, tools, mcp_context)

	@staticmethod
	def _request_token_budget(mcp_context) -> int | None:
		return request_token_budget(mcp_context)
