"""Evidence-provider preference rules for scoped multi-document requests."""

import uuid

from shared_layer.logging import StructuredLogger

from ..materialization.artifact_contracts import admissible_context_artifacts, provided_artifacts

logger = StructuredLogger.get_logger("mcp-client")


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
	tool_by_name = {
		getattr(tool, "name", ""): tool
		for tool in tools or []
		if getattr(tool, "name", "")
	}
	if _has_artifact_consumer_call(client, tool_calls, tool_by_name):
		logger.info(
			"Preserving selected artifact consumer tools for scoped multi-document overview",
			extra={
				"business_id": business_id,
				"selected_tools": [call.get("name") for call in tool_calls],
				"document_count": len(client._request_document_scope_values(mcp_context)),
			},
		)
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


def _has_artifact_consumer_call(client, tool_calls: list[dict], tool_by_name: dict) -> bool:
	"""Return true when a selected tool declares materialized context inputs."""
	for call in tool_calls or []:
		tool = tool_by_name.get(call.get("name"))
		if not tool:
			continue
		if admissible_context_artifacts(client._tool_metadata(tool)):
			return True
	return False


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
