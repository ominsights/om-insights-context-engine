"""Artifact materialization helpers for MCPClient."""

import re
import uuid

from shared_layer.logging import StructuredLogger

from .artifacts import provided_artifacts, required_artifacts

logger = StructuredLogger.get_logger("mcp-client")


def auto_materialize_missing_providers(
	client,
	tool_calls: list[dict],
	tools: list,
	tool_by_name: dict,
	mcp_context,
) -> tuple[list[dict], list[str], list[dict]]:
	"""
	Auto-insert safe provider tools when the LLM selects a consumer
	without its required provider.

	Returns (updated_tool_calls, auto_inserted_tool_names, warnings).
	"""
	warnings: list[dict] = []
	auto_inserted: list[str] = []

	if not client.auto_materialization_enabled or client.auto_materialization_max_insertions < 1:
		return tool_calls, auto_inserted, warnings

	max_insertions = client.auto_materialization_max_insertions
	policy = getattr(mcp_context, "policy", None)
	max_tool_calls = getattr(policy, "max_tool_calls", None) if policy else None
	if max_tool_calls:
		remaining_policy_slots = max(0, int(max_tool_calls) - len(tool_calls))
		if remaining_policy_slots <= 0:
			warnings.append({
				"code": "AUTO_MATERIALIZATION_POLICY_CAP",
				"message": "Auto-materialization skipped because max_tool_calls policy has no remaining slots",
				"stage": "tool_execution", "severity": "warning",
			})
			return tool_calls, auto_inserted, warnings
		max_insertions = min(max_insertions, remaining_policy_slots)

	selected_names = {call.get("name") for call in tool_calls}

	# Collect all artifact types already provided by selected tools
	provided_types: set[str] = set()
	for call in tool_calls:
		tool = tool_by_name.get(call.get("name"))
		if tool:
			for art_type in provided_artifacts(client._tool_metadata(tool)):
				provided_types.add(art_type)

	# Collect all artifact types required by selected tools but not provided
	missing_types: set[str] = set()
	for call in tool_calls:
		tool = tool_by_name.get(call.get("name"))
		if tool:
			for art_type in required_artifacts(client._tool_metadata(tool)):
				if art_type not in provided_types:
					missing_types.add(art_type)

	if not missing_types:
		return tool_calls, auto_inserted, warnings

	# Find provider tools from the full available set (not just selected)
	insertions = 0
	for missing_type in sorted(missing_types):
		if insertions >= max_insertions:
			break

		provider = client._find_provider_tool(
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
		base_args = client._auto_materialization_base_args(mcp_context, tool_calls, provider)

		auto_call = {
			"name": provider_name,
			"args": dict(base_args),
			"id": str(uuid.uuid4()),
		}
		# Prepend so providers run in the first DAG phase
		tool_calls = [auto_call] + tool_calls
		selected_names.add(provider_name)
		for art_type in provided_artifacts(client._tool_metadata(provider)):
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


def auto_materialization_base_args(client, mcp_context, tool_calls: list[dict], provider=None) -> dict:
	"""
	Build generic provider args from request context.

	CE should not know which scope fields matter to a provider. It passes the
	effective query and request filters that already belong to this request;
	MCP tool input resolvers remain responsible for tool-specific fields.
	"""
	request = getattr(mcp_context, "request", None)
	base_args = {}
	query = getattr(request, "query", None)
	if query:
		base_args["query"] = query
	else:
		for call in tool_calls:
			query_arg = (call.get("args") or {}).get("query")
			if query_arg:
				base_args["query"] = query_arg
				break
	request_filters = getattr(request, "filters", None) or {}
	if isinstance(request_filters, dict):
		properties = client._tool_input_properties(provider) if provider else set()
		for key, value in request_filters.items():
			if key and value is not None and (not provider or key in properties):
				base_args.setdefault(key, value)
	active_focus = (getattr(mcp_context, "memory", {}) or {}).get("active_focus")
	if isinstance(active_focus, dict) and active_focus.get("focus_type") == "document":
		focused_document = active_focus.get("document_id") or active_focus.get("document_filename")
		if focused_document:
			base_args.setdefault("document_id", focused_document)
	if provider and not base_args.get("document_id") and not base_args.get("document_ids") and not base_args.get("project_id"):
		properties = client._tool_input_properties(provider)
		document_values = request_document_scope_values(mcp_context)
		if supports_document_list_scope(client, provider) and document_values:
			base_args["document_ids"] = document_values
		elif "document_id" in properties and len(document_values) == 1:
			base_args["document_id"] = document_values[0]
	return base_args


def request_document_scope_values(mcp_context) -> list[str]:
	request = getattr(mcp_context, "request", None)
	values = []
	active_focus = (getattr(mcp_context, "memory", {}) or {}).get("active_focus")
	if isinstance(active_focus, dict) and active_focus.get("focus_type") == "multi_document":
		values.extend(active_focus.get("document_ids") or [])
		values.extend(active_focus.get("document_filenames") or [])
	values.extend(getattr(request, "document_filenames", None) or [])
	normalized = []
	seen = set()
	for value in values:
		text = str(value or "").strip()
		if not text or text in seen:
			continue
		seen.add(text)
		normalized.append(text)
	return normalized


def is_request_multi_document_overview(query: str, mcp_context) -> bool:
	document_values = request_document_scope_values(mcp_context)
	if len(document_values) <= 1:
		return False
	words = set(re.findall(r"\w+", (query or "").lower()))
	actions = {"summarize", "summary", "overview", "explain", "describe"}
	referents = {"all", "each", "every", "other", "them", "these", "those", "documents", "docs", "files"}
	has_document_reference = bool(words & referents) or any(word.startswith("doc") for word in words)
	has_overview_action = bool(words & actions)
	has_plural_reference = bool(words & referents)
	return has_document_reference and (has_overview_action or has_plural_reference)


def supports_document_list_scope(client, tool) -> bool:
	properties = client._tool_input_properties(tool)
	return "document_ids" in properties


def find_provider_tool(
	client,
	artifact_type: str,
	tools: list,
	*,
	exclude_names: set[str],
	available_artifact_types: set[str],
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
		metadata = client._tool_metadata(tool)
		visibility = str(metadata.get("selection_visibility") or "auto_selectable").lower()
		if visibility in {"explicit_only", "hidden"}:
			continue
		if artifact_type not in provided_artifacts(metadata):
			continue
		provider_requirements = set(required_artifacts(metadata))
		if not provider_requirements.issubset(available_artifact_types):
			continue
		side_effect = str(metadata.get("side_effect", "") or "").lower()
		if not side_effect or side_effect not in client.auto_materialization_allowed_side_effects:
			continue
		candidates.append(tool)

	if not candidates:
		return None
	# Prefer tools with fewer requirements themselves (simpler = better provider)
	candidates.sort(key=lambda t: len(required_artifacts(client._tool_metadata(t))))
	return candidates[0]


class MaterializationMixin:
	def _auto_materialize_missing_providers(
		self, tool_calls: list[dict], tools: list, tool_by_name: dict, mcp_context,
	) -> tuple[list[dict], list[str], list[dict]]:
		return auto_materialize_missing_providers(self, tool_calls, tools, tool_by_name, mcp_context)

	def _auto_materialization_base_args(self, mcp_context, tool_calls: list[dict], provider=None) -> dict:
		return auto_materialization_base_args(self, mcp_context, tool_calls, provider)

	@staticmethod
	def _request_document_scope_values(mcp_context) -> list[str]:
		return request_document_scope_values(mcp_context)

	def _is_request_multi_document_overview(self, query: str, mcp_context) -> bool:
		return is_request_multi_document_overview(query, mcp_context)

	def _supports_document_list_scope(self, tool) -> bool:
		return supports_document_list_scope(self, tool)

	def _find_provider_tool(
		self, artifact_type: str, tools: list,
		*, exclude_names: set[str], available_artifact_types: set[str],
	):
		return find_provider_tool(
			self,
			artifact_type,
			tools,
			exclude_names=exclude_names,
			available_artifact_types=available_artifact_types,
		)
