"""Provider selection and base-argument building for artifact materialization."""

from context_engine.scope import has_trusted_document_scope

from .artifact_contracts import provided_artifacts, required_artifacts
from .scope_values import (
	active_document_value,
	active_project_value,
	has_active_scope,
	request_document_scope_values,
	supports_document_list_scope,
)


def auto_materialization_base_args(client, mcp_context, tool_calls: list[dict], provider=None) -> dict:
	"""
	Build generic provider args from request context.

	CE passes the effective query and trusted request filters it already owns;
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
	request_scope_filters = getattr(request, "filters", None) or {}
	if isinstance(request_scope_filters, dict):
		properties = client._tool_input_properties(provider) if provider else set()
		for key, value in request_scope_filters.items():
			if key and value is not None and (not provider or key in properties):
				base_args.setdefault(key, value)
	focused_document = active_document_value(mcp_context)
	if focused_document:
		if provider:
			properties = client._tool_input_properties(provider)
			if "document_id" in properties:
				base_args.setdefault("document_id", focused_document)
			elif "document_ids" in properties:
				base_args.setdefault("document_ids", [focused_document])
		else:
			base_args.setdefault("document_id", focused_document)
	focused_project = active_project_value(mcp_context)
	if focused_project:
		if provider:
			properties = client._tool_input_properties(provider)
			if "project_id" in properties:
				base_args.setdefault("project_id", focused_project)
		else:
			base_args.setdefault("project_id", focused_project)
	if (
		provider
		and (has_trusted_document_scope(request) or has_active_scope(mcp_context))
		and not base_args.get("document_id")
		and not base_args.get("document_ids")
		and not base_args.get("project_id")
	):
		properties = client._tool_input_properties(provider)
		document_values = request_document_scope_values(mcp_context)
		if supports_document_list_scope(client, provider) and document_values:
			base_args["document_ids"] = document_values
		elif "document_id" in properties and len(document_values) == 1:
			base_args["document_id"] = document_values[0]
	return base_args


def find_provider_tool(
	client,
	artifact_type: str,
	tools: list,
	*,
	exclude_names: set[str],
	available_artifact_types: set[str],
	allow_unresolved_requirements: bool = False,
):
	"""
	Find the best available tool that provides the given artifact type.

	Only considers tools with declared allowed side_effect values, skips
	non-auto-selectable tools, and avoids tools already selected this turn.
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
		if not allow_unresolved_requirements and not provider_requirements.issubset(available_artifact_types):
			continue
		side_effect = str(metadata.get("side_effect", "") or "").lower()
		if not side_effect or side_effect not in client.auto_materialization_allowed_side_effects:
			continue
		candidates.append(tool)

	if not candidates:
		return None
	candidates.sort(key=lambda candidate: len(required_artifacts(client._tool_metadata(candidate))))
	return candidates[0]
