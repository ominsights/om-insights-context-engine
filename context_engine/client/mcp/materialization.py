"""Artifact materialization helpers for MCPClient."""

import re
import uuid

from shared_layer.logging import StructuredLogger

from context_engine.scope_contract import (
    has_active_document_scope,
    has_concrete_evidence_scope,
    has_explicit_document_intent,
    has_trusted_document_scope,
    request_filters,
)

from .artifacts import optional_materialization_artifacts, provided_artifacts, required_artifacts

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
    request = getattr(mcp_context, "request", None)
    query = str(getattr(request, "query", "") or "")
    has_scope = has_concrete_evidence_scope(request, mcp_context)
    has_document_intent = has_explicit_document_intent(query)
    for call in tool_calls:
        tool = tool_by_name.get(call.get("name"))
        if tool:
            metadata = client._tool_metadata(tool)
            candidate_artifacts = required_artifacts(metadata)
            if has_scope:
                candidate_artifacts.extend(optional_materialization_artifacts(metadata, scoped=True))
            for art_type in candidate_artifacts:
                if art_type not in provided_types:
                    missing_types.add(art_type)

    if not missing_types:
        return tool_calls, auto_inserted, warnings

    # Find provider tools from the full available set (not just selected)
    insertions = 0
    for missing_type in sorted(missing_types):
        if insertions >= max_insertions:
            break
        if missing_type == "evidence_chunks" and not has_scope:
            skipped_consumers = unsatisfied_artifact_consumers(client, tool_calls, tool_by_name, missing_type)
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
                _mark_blocked_tools(mcp_context, skipped_consumers, reason="missing_evidence_scope")
                warnings.append({
                    "code": "UNSCOPED_EVIDENCE_CONSUMER_SKIPPED",
                    "message": f"Document-evidence tool(s) require selected document/project scope: {skipped_consumers}",
                    "stage": "tool_execution",
                    "severity": "warning",
                    "tool_names": skipped_consumers,
                })
            continue

        provider = client._find_provider_tool(
            missing_type, tools, exclude_names=selected_names,
            available_artifact_types=provided_types,
        )
        if not provider:
            skipped_consumers = unsatisfied_artifact_consumers(client, tool_calls, tool_by_name, missing_type)
            if skipped_consumers:
                _mark_blocked_tools(mcp_context, skipped_consumers, reason=f"missing_provider:{missing_type}")
            warnings.append({
                "code": "AUTO_MATERIALIZATION_NO_PROVIDER",
                "message": f"No eligible provider found for required artifact '{missing_type}'",
                "stage": "tool_execution",
                "severity": "warning",
                "tool_names": skipped_consumers,
            })
            continue

        provider_name = getattr(provider, "name", "")
        base_args = client._auto_materialization_base_args(mcp_context, tool_calls, provider)
        mark_optional_materialization_consumers(client, tool_calls, tool_by_name, missing_type, has_scope=has_scope)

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


def mark_optional_materialization_consumers(
    client,
    tool_calls: list[dict],
    tool_by_name: dict,
    artifact_type: str,
    *,
    has_scope: bool,
) -> None:
    """Make optional scoped context wait for the provider once CE chose to fetch it."""
    for call in tool_calls:
        metadata = client._tool_metadata(tool_by_name.get(call.get("name")))
        if artifact_type not in optional_materialization_artifacts(metadata, scoped=has_scope):
            continue
        wait_for = call.setdefault("_optional_materialized_artifacts", [])
        if artifact_type not in wait_for:
            wait_for.append(artifact_type)


def unsatisfied_artifact_consumers(
    client,
    tool_calls: list[dict],
    tool_by_name: dict,
    artifact_type: str,
) -> list[str]:
    """Return hard evidence consumers that cannot be satisfied for this turn."""
    skipped: list[str] = []
    for call in tool_calls:
        name = call.get("name")
        metadata = client._tool_metadata(tool_by_name.get(name))
        if artifact_type in required_artifacts(metadata):
            skipped.append(str(name))
    return skipped


def _mark_blocked_tools(mcp_context, tool_names: list[str], *, reason: str) -> None:
    strategy = getattr(mcp_context, "context_strategy", None)
    actual = getattr(strategy, "actual", None)
    if not strategy or not actual:
        return
    existing = list(getattr(actual, "blocked_tools", []) or [])
    reasons = list(getattr(actual, "blocked_tool_reasons", []) or [])
    for name in tool_names:
        if name and name not in existing:
            existing.append(name)
            reasons.append({"tool": name, "reason": reason})
    strategy.mark_actual(blocked_tools=existing, blocked_tool_reasons=reasons)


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
    focused_document = _active_document_value(mcp_context)
    if focused_document:
        if provider:
            properties = client._tool_input_properties(provider)
            if "document_id" in properties:
                base_args.setdefault("document_id", focused_document)
            elif "document_ids" in properties:
                base_args.setdefault("document_ids", [focused_document])
        else:
            base_args.setdefault("document_id", focused_document)
    if provider and (has_trusted_document_scope(request) or _has_active_document_scope(mcp_context)) and not base_args.get("document_id") and not base_args.get("document_ids") and not base_args.get("project_id"):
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
    filters = request_filters(request)
    values.extend(_list_value(filters.get("document_ids")))
    values.extend(_list_value(filters.get("document_id")))
    active_focus = (getattr(mcp_context, "memory", {}) or {}).get("active_focus")
    if isinstance(active_focus, dict) and active_focus.get("focus_type") == "multi_document":
        values.extend(active_focus.get("document_ids") or [])
        values.extend(active_focus.get("document_filenames") or [])
    normalized = []
    seen = set()
    for value in values:
        text = str(value or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        normalized.append(text)
    return normalized


def _list_value(value) -> list:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def _has_active_document_scope(mcp_context) -> bool:
    return has_active_document_scope(mcp_context)


def _active_document_value(mcp_context) -> str | None:
    active_focus = (getattr(mcp_context, "memory", {}) or {}).get("active_focus")
    if isinstance(active_focus, dict) and active_focus.get("focus_type") == "document":
        value = active_focus.get("document_id") or active_focus.get("document_filename")
        text = str(value or "").strip()
        return text or None
    return None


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
