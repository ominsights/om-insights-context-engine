"""Artifact materialization delegate for MCPServerToolStageAdapter."""

import uuid

from shared_layer.logging import StructuredLogger

from context_engine.adapters.mcp_server.delegates import ToolStageDelegate
from context_engine.scope import has_concrete_evidence_scope, has_explicit_document_intent

from .artifact_contracts import optional_materialization_artifacts, provided_artifacts, required_artifacts
from .consumer_status import (
	mark_blocked_tools,
	mark_optional_materialization_consumers,
	unsatisfied_artifact_consumers,
)
from .evidence_plan_application import apply_evidence_plan
from .provider_selection import auto_materialization_base_args, find_provider_tool
from .scope_values import (
	is_request_multi_document_overview,
	request_document_scope_values,
	supports_document_list_scope,
)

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
	"""
	warnings: list[dict] = []
	auto_inserted: list[str] = []

	if not client.auto_materialization_enabled or client.auto_materialization_max_insertions < 1:
		return tool_calls, auto_inserted, warnings

	provided_types = _provided_artifact_types(client, tool_calls, tool_by_name)
	missing_types = _missing_artifact_types(client, tool_calls, tool_by_name, provided_types, mcp_context)
	if getattr(mcp_context, "evidence_plan", None):
		missing_types = {artifact_type for artifact_type in missing_types if artifact_type != "evidence_chunks"}
	if not missing_types:
		return tool_calls, auto_inserted, warnings

	max_insertions = _remaining_auto_materialization_slots(client, mcp_context, len(tool_calls), warnings)
	if max_insertions <= 0:
		return tool_calls, auto_inserted, warnings

	selected_names = {call.get("name") for call in tool_calls}
	request = getattr(mcp_context, "request", None)
	query = str(getattr(request, "query", "") or "")
	has_scope = has_concrete_evidence_scope(request, mcp_context)
	has_document_intent = has_explicit_document_intent(query)
	reported_missing: set[str] = set()
	reported_unscoped_evidence = False

	while len(auto_inserted) < max_insertions:
		provided_types = _provided_artifact_types(client, tool_calls, tool_by_name)
		missing_types = _missing_artifact_types(client, tool_calls, tool_by_name, provided_types, mcp_context)
		if getattr(mcp_context, "evidence_plan", None):
			missing_types = {artifact_type for artifact_type in missing_types if artifact_type != "evidence_chunks"}
		if not missing_types:
			break

		inserted_this_round = False
		for missing_type in sorted(missing_types):
			if len(auto_inserted) >= max_insertions:
				break
			if missing_type == "evidence_chunks" and not has_scope:
				if not reported_unscoped_evidence:
					_record_unscoped_evidence_consumers(
						client,
						tool_calls,
						tool_by_name,
						mcp_context,
						has_document_intent=has_document_intent,
						warnings=warnings,
					)
					reported_unscoped_evidence = True
				continue

			provider = client._find_provider_tool(
				missing_type,
				tools,
				exclude_names=selected_names,
				available_artifact_types=provided_types,
				allow_unresolved_requirements=True,
			)
			if not provider:
				if missing_type not in reported_missing:
					_record_missing_provider(client, tool_calls, tool_by_name, mcp_context, missing_type, warnings)
					reported_missing.add(missing_type)
				continue

			provider_name = getattr(provider, "name", "")
			base_args = client._auto_materialization_base_args(mcp_context, tool_calls, provider)
			mark_optional_materialization_consumers(client, tool_calls, tool_by_name, missing_type, has_scope=has_scope)

			auto_call = {
				"name": provider_name,
				"args": dict(base_args),
				"id": str(uuid.uuid4()),
			}
			tool_calls = [auto_call] + tool_calls
			selected_names.add(provider_name)
			auto_inserted.append(provider_name)
			inserted_this_round = True

			logger.info(
				f"Auto-materialized provider tool '{provider_name}' for artifact '{missing_type}'",
				extra={"provider_tool": provider_name, "missing_artifact": missing_type},
			)
			break

		if not inserted_this_round:
			break

	if len(auto_inserted) >= max_insertions:
		provided_types = _provided_artifact_types(client, tool_calls, tool_by_name)
		remaining_missing = _missing_artifact_types(client, tool_calls, tool_by_name, provided_types, mcp_context)
		if getattr(mcp_context, "evidence_plan", None):
			remaining_missing = {artifact_type for artifact_type in remaining_missing if artifact_type != "evidence_chunks"}
		if remaining_missing:
			warnings.append({
				"code": "AUTO_MATERIALIZATION_POLICY_CAP",
				"message": "Auto-materialization stopped before all required artifacts were provided because the insertion cap was reached",
				"stage": "tool_execution",
				"severity": "warning",
				"missing_artifacts": sorted(remaining_missing),
			})

	if auto_inserted:
		warnings.append({
			"code": "AUTO_MATERIALIZATION_APPLIED",
			"message": f"Auto-inserted provider tool(s): {auto_inserted}",
			"stage": "tool_execution",
			"severity": "info",
		})

	return tool_calls, auto_inserted, warnings


def _remaining_auto_materialization_slots(client, mcp_context, selected_count: int, warnings: list[dict]) -> int:
	max_insertions = client.auto_materialization_max_insertions
	policy = getattr(mcp_context, "policy", None)
	max_tool_calls = getattr(policy, "max_tool_calls", None) if policy else None
	if max_tool_calls:
		remaining_policy_slots = max(0, int(max_tool_calls) - selected_count)
		if remaining_policy_slots <= 0:
			warnings.append({
				"code": "AUTO_MATERIALIZATION_POLICY_CAP",
				"message": "Auto-materialization skipped because max_tool_calls policy has no remaining slots",
				"stage": "tool_execution",
				"severity": "warning",
			})
			return 0
		max_insertions = min(max_insertions, remaining_policy_slots)
	return max_insertions


def _provided_artifact_types(client, tool_calls: list[dict], tool_by_name: dict) -> set[str]:
	provided_types: set[str] = set()
	for call in tool_calls:
		tool = tool_by_name.get(call.get("name"))
		if tool:
			for art_type in provided_artifacts(client._tool_metadata(tool)):
				provided_types.add(art_type)
	return provided_types


def _missing_artifact_types(
	client,
	tool_calls: list[dict],
	tool_by_name: dict,
	provided_types: set[str],
	mcp_context,
) -> set[str]:
	missing_types: set[str] = set()
	request = getattr(mcp_context, "request", None)
	has_scope = has_concrete_evidence_scope(request, mcp_context)
	ce_evidence_plan = getattr(mcp_context, "evidence_plan", None)
	for call in tool_calls:
		tool = tool_by_name.get(call.get("name"))
		if not tool:
			continue
		metadata = client._tool_metadata(tool)
		candidate_artifacts = required_artifacts(metadata)
		if has_scope and ce_evidence_plan is None:
			candidate_artifacts.extend(optional_materialization_artifacts(metadata, scoped=True))
		for art_type in candidate_artifacts:
			if art_type not in provided_types:
				missing_types.add(art_type)
	return missing_types


def _record_unscoped_evidence_consumers(
	client,
	tool_calls: list[dict],
	tool_by_name: dict,
	mcp_context,
	*,
	has_document_intent: bool,
	warnings: list[dict],
) -> None:
	skipped_consumers = unsatisfied_artifact_consumers(client, tool_calls, tool_by_name, "evidence_chunks")
	warnings.append({
		"code": "EVIDENCE_SCOPE_REQUIRED",
		"message": (
			"Document evidence was not retrieved because no document or project scope was selected"
			+ ("; the query mentioned documents, but intent alone is not a safe retrieval scope" if has_document_intent else "")
		),
		"stage": "tool_execution",
		"severity": "warning",
		"tool_names": skipped_consumers,
	})
	if skipped_consumers:
		mark_blocked_tools(mcp_context, skipped_consumers, reason="missing_evidence_scope")
		warnings.append({
			"code": "UNSCOPED_EVIDENCE_CONSUMER_SKIPPED",
			"message": f"Document-evidence tool(s) require selected document/project scope: {skipped_consumers}",
			"stage": "tool_execution",
			"severity": "warning",
			"tool_names": skipped_consumers,
		})


def _record_missing_provider(
	client,
	tool_calls: list[dict],
	tool_by_name: dict,
	mcp_context,
	missing_type: str,
	warnings: list[dict],
) -> None:
	skipped_consumers = unsatisfied_artifact_consumers(client, tool_calls, tool_by_name, missing_type)
	if skipped_consumers:
		mark_blocked_tools(mcp_context, skipped_consumers, reason=f"missing_provider:{missing_type}")
	warnings.append({
		"code": "AUTO_MATERIALIZATION_NO_PROVIDER",
		"message": f"No eligible provider found for required artifact '{missing_type}'",
		"stage": "tool_execution",
		"severity": "warning",
		"tool_names": skipped_consumers,
	})


class ArtifactMaterialization(ToolStageDelegate):
	def auto_materialize_missing_providers(
		self, tool_calls: list[dict], tools: list, tool_by_name: dict, mcp_context,
	) -> tuple[list[dict], list[str], list[dict]]:
		return self._auto_materialize_missing_providers(tool_calls, tools, tool_by_name, mcp_context)

	def _auto_materialize_missing_providers(
		self, tool_calls: list[dict], tools: list, tool_by_name: dict, mcp_context,
	) -> tuple[list[dict], list[str], list[dict]]:
		return auto_materialize_missing_providers(self, tool_calls, tools, tool_by_name, mcp_context)

	def _apply_evidence_plan(
		self, tool_calls: list[dict], tools: list, tool_by_name: dict, mcp_context,
	) -> tuple[list[dict], list[str], list[dict]]:
		return apply_evidence_plan(self, tool_calls, tools, tool_by_name, mcp_context)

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
		allow_unresolved_requirements: bool = False,
	):
		return find_provider_tool(
			self,
			artifact_type,
			tools,
			exclude_names=exclude_names,
			available_artifact_types=available_artifact_types,
			allow_unresolved_requirements=allow_unresolved_requirements,
		)
