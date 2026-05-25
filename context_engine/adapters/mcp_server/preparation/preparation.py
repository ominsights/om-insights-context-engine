"""Tool-call preparation delegate for MCPServerToolStageAdapter."""

from context_engine.adapters.mcp_server.delegates import ToolStageDelegate

from .budget_hints import apply_result_budget_hints, request_token_budget
from .broad_document_search_policy import enforce_broad_document_search_policy
from .dedupe import collapse_duplicate_read_only_calls, dedupe_identical_tool_calls
from .evidence_provider import (
	find_scoped_evidence_provider_tool,
	prefer_evidence_provider_for_multi_document_overview,
)
from .policy import cap_tool_calls_by_policy, log_selected_tools
from .scope_injection import inject_request_document_scope, inject_request_filters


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
		mcp_context=mcp_context,
	)
	client._ensure_tool_call_ids(tool_calls)
	client._hydrate_tool_call_args(query, tool_calls, tool_by_name)
	tool_calls = client._dedupe_identical_tool_calls(tool_calls, business_id)
	tool_calls = client._collapse_duplicate_read_only_calls(tool_calls, tool_by_name, active_tools, business_id)
	tool_calls = client._prefer_evidence_provider_for_multi_document_overview(
		query, tool_calls, tools, active_tools, mcp_context, business_id
	)
	tool_calls, broad_search_warnings = client._enforce_broad_document_search_policy(
		query=query,
		tool_calls=tool_calls,
		tool_by_name=tool_by_name,
		active_tools=active_tools,
		mcp_context=mcp_context,
		request_filters=request_filters,
	)
	warnings.extend(broad_search_warnings)
	client._log_selected_tools(tool_calls, active_tools, request_filters, business_id)
	tool_calls = client._cap_tool_calls_by_policy(tool_calls, policy, business_id)
	client._inject_request_filters(tool_calls, tool_by_name, request_filters)
	client._inject_request_document_scope(tool_calls, tool_by_name, mcp_context, business_id)
	client._apply_result_budget_hints(tool_calls, tools, mcp_context)
	return tool_calls, warnings


class ToolPreparation(ToolStageDelegate):
	def prepare_tool_calls(self, **kwargs) -> tuple[list[dict], list[dict]]:
		return self._prepare_tool_calls(**kwargs)

	def _prepare_tool_calls(
		self,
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

	def _collapse_duplicate_read_only_calls(
		self,
		tool_calls: list[dict],
		tool_by_name: dict,
		active_tools,
		business_id: str,
	) -> list[dict]:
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

	def _enforce_broad_document_search_policy(
		self,
		*,
		query: str,
		tool_calls: list[dict],
		tool_by_name: dict,
		active_tools,
		mcp_context,
		request_filters: dict | None = None,
	) -> tuple[list[dict], list[dict]]:
		return enforce_broad_document_search_policy(
			self,
			query=query,
			tool_calls=tool_calls,
			tool_by_name=tool_by_name,
			active_tools=active_tools,
			mcp_context=mcp_context,
			request_filters=request_filters,
		)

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
