"""Bounded single-turn retrieval recovery delegate for MCPServerToolStageAdapter."""

import asyncio
import uuid

from context_engine.observability.safe_payloads import query_log_meta, text_list_log_meta, text_log_meta
from context_engine.adapters.mcp_server.delegates import ToolStageDelegate
from shared_layer.logging import StructuredLogger

from .alternative_query_generator import generate_alternative_queries
from .empty_result_detector import are_all_results_empty

logger = StructuredLogger.get_logger("mcp-client")


async def maybe_recover_retrieval(
	client,
	*,
	query: str,
	tool_result_messages: list,
	tool_calls: list[dict],
	tools: list,
	mcp_context,
	business_id: str,
	request_filters: dict,
	active_tools,
	generic_help_query: bool,
	deadline: float,
) -> tuple[list, list[dict], list[dict]]:
	"""Attempt retrieval recovery only when the selected tools returned no evidence."""
	query_type = getattr(getattr(mcp_context, "context_strategy", None), "query_type", None)
	if (
		not are_all_results_empty(tool_result_messages)
		or active_tools
		or generic_help_query
		or query_type == "conversational"
		or not client._looks_document_grounded_query((query or "").lower(), query_type or "unknown")
	):
		return tool_result_messages, tool_calls, []

	retrieval_tool_name = client._resolve_retrieval_tool_name(tools)
	if not retrieval_tool_name:
		return tool_result_messages, tool_calls, [client._stage_warning(
			"RETRIEVAL_RECOVERY_SKIPPED",
			"Retrieval recovery skipped because no retrieval tool was available",
			"tool_execution",
		)]

	if client._remaining_seconds(deadline) < client.min_recovery_budget_seconds:
		return tool_result_messages, tool_calls, [client._stage_warning(
			"RETRIEVAL_RECOVERY_SKIPPED",
			"Retrieval recovery skipped because the remaining request budget was too small",
			"tool_execution",
		)]

	recovered_results, recovery_calls, recovery_warnings = await attempt_retrieval_recovery(
		client,
		original_query=query,
		tools=tools,
		mcp_context=mcp_context,
		called_tool_names={tc.get("name") for tc in tool_calls},
		business_id=business_id,
		request_filters=request_filters,
		deadline=deadline,
		retrieval_tool_name=retrieval_tool_name,
	)
	if recovered_results:
		return recovered_results, recovery_calls, recovery_warnings
	return tool_result_messages, tool_calls, recovery_warnings


async def attempt_retrieval_recovery(
	client,
	*,
	original_query: str,
	tools,
	mcp_context,
	called_tool_names: set,
	business_id: str,
	request_filters: dict,
	deadline: float,
	retrieval_tool_name: str,
) -> tuple[list, list[dict], list[dict]]:
	"""Run one bounded recovery attempt when selected tools returned no evidence."""
	warnings = []

	if retrieval_tool_name not in called_tool_names:
		original_results, original_call, fallback_warnings = await _try_original_query_fallback(
			client,
			original_query=original_query,
			tools=tools,
			mcp_context=mcp_context,
			business_id=business_id,
			request_filters=request_filters,
			deadline=deadline,
			retrieval_tool_name=retrieval_tool_name,
			called_tool_names=called_tool_names,
		)
		warnings.extend(fallback_warnings)
		if original_results:
			return original_results, original_call, warnings
		if _last_warning_is_deadline_skip(warnings):
			return [], [], warnings

	alternatives, generation_warnings = await _generate_bounded_alternatives(
		client,
		original_query=original_query,
		mcp_context=mcp_context,
		business_id=business_id,
		deadline=deadline,
	)
	warnings.extend(generation_warnings)
	if not alternatives:
		return [], [], warnings

	logger.info(
		f"Retrieval recovery: trying {len(alternatives)} alternative queries",
		extra={"business_id": business_id, **query_log_meta(original_query), **text_list_log_meta("alternative_query", alternatives)},
	)

	execution_timeout = client._bounded_timeout(deadline, client.tool_execution_timeout_seconds, min_required=1.0)
	if execution_timeout is None:
		warnings.append({
			"code": "RETRIEVAL_RECOVERY_SKIPPED",
			"message": "Retrieval recovery skipped before alternative execution because the request deadline was nearly exhausted",
			"stage": "tool_execution",
			"severity": "warning",
		})
		return [], [], warnings

	recovery_calls = [
		{"name": retrieval_tool_name, "args": {"query": alt}, "id": str(uuid.uuid4())}
		for alt in alternatives
	]
	tool_by_name = {getattr(tool, "name", ""): tool for tool in tools}
	client._inject_request_filters(recovery_calls, tool_by_name, request_filters)
	client._inject_request_document_scope(recovery_calls, tool_by_name, mcp_context, business_id)
	client._apply_result_budget_hints(recovery_calls, tools, mcp_context)

	recovery_results = await client.tool_executor.execute(
		recovery_calls,
		tools,
		config=getattr(mcp_context, "langchain_config", None),
		business_id=business_id,
		session_id=mcp_context.session_id,
		conversation_id=mcp_context.conversation_id,
		timeout_override=execution_timeout,
		user_id=getattr(mcp_context.request, "user_id", None),
		idempotency_key=client._request_idempotency_key(mcp_context),
	)

	non_empty = [
		(msg, call) for msg, call in zip(recovery_results, recovery_calls)
		if not are_all_results_empty([msg])
	]

	if non_empty:
		best_msg, best_call = non_empty[0]
		alt_query = best_call["args"]["query"]
		warnings.append({
			"code": "RETRIEVAL_RECOVERY_USED",
			"message": "Original search returned empty. Found results using an alternative query",
			"stage": "tool_execution",
			"severity": "info",
		})
		logger.info(
			"Retrieval recovery succeeded with alternative query",
			extra={"business_id": business_id, **query_log_meta(original_query), **text_log_meta("successful_alternative", alt_query)},
		)
		return [best_msg], [best_call], warnings

	warnings.append({
		"code": "RETRIEVAL_RECOVERY_EXHAUSTED",
		"message": f"Tried {len(alternatives)} alternative queries, none found results",
		"stage": "tool_execution",
		"severity": "warning",
	})
	return [], [], warnings


async def _try_original_query_fallback(
	client,
	*,
	original_query: str,
	tools,
	mcp_context,
	business_id: str,
	request_filters: dict,
	deadline: float,
	retrieval_tool_name: str,
	called_tool_names: set,
) -> tuple[list, list[dict], list[dict]]:
	logger.info(
		"Original tools returned empty -- trying retrieval tool with original query",
		extra={
			"business_id": business_id,
			"retrieval_tool": retrieval_tool_name,
			"original_tools": list(called_tool_names),
		},
	)

	execution_timeout = client._bounded_timeout(deadline, client.tool_execution_timeout_seconds, min_required=1.0)
	if execution_timeout is None:
		return [], [], [{
			"code": "RETRIEVAL_RECOVERY_SKIPPED",
			"message": "Retrieval recovery skipped before original-query fallback because the request deadline was nearly exhausted",
			"stage": "tool_execution",
			"severity": "warning",
		}]

	original_call = [{"name": retrieval_tool_name, "args": {"query": original_query}, "id": str(uuid.uuid4())}]
	tool_by_name = {getattr(tool, "name", ""): tool for tool in tools}
	client._inject_request_filters(original_call, tool_by_name, request_filters)
	client._inject_request_document_scope(original_call, tool_by_name, mcp_context, business_id)
	client._apply_result_budget_hints(original_call, tools, mcp_context)
	original_results = await client.tool_executor.execute(
		original_call,
		tools,
		config=getattr(mcp_context, "langchain_config", None),
		business_id=business_id,
		session_id=mcp_context.session_id,
		conversation_id=mcp_context.conversation_id,
		timeout_override=execution_timeout,
		user_id=getattr(mcp_context.request, "user_id", None),
		idempotency_key=client._request_idempotency_key(mcp_context),
	)

	if not are_all_results_empty(original_results):
		return original_results, original_call, [{
			"code": "TOOL_FALLBACK_USED",
			"message": f"Original tools returned empty; retrieval tool '{retrieval_tool_name}' found results",
			"stage": "tool_execution",
			"severity": "info",
		}]

	return [], [], []


async def _generate_bounded_alternatives(
	client,
	*,
	original_query: str,
	mcp_context,
	business_id: str,
	deadline: float,
) -> tuple[list[str], list[dict]]:
	generation_timeout = client._bounded_timeout(deadline, client.recovery_generation_timeout_seconds, min_required=0.5)
	if generation_timeout is None:
		return [], [{
			"code": "RETRIEVAL_RECOVERY_SKIPPED",
			"message": "Retrieval recovery skipped before alternative generation because the request deadline was nearly exhausted",
			"stage": "tool_execution",
			"severity": "warning",
		}]

	try:
		alternatives = await asyncio.wait_for(
			generate_alternative_queries(client, original_query, mcp_context),
			timeout=generation_timeout,
		)
	except Exception as e:
		logger.warning(
			"Alternative query generation failed",
			extra={"business_id": business_id, "error_type": type(e).__name__},
		)
		return [], [{
			"code": "RETRIEVAL_RECOVERY_FAILED",
			"message": "Could not generate alternative queries",
			"stage": "tool_execution",
			"severity": "warning",
		}]
	return alternatives, []


def _last_warning_is_deadline_skip(warnings: list[dict]) -> bool:
	return bool(warnings and warnings[-1].get("code") == "RETRIEVAL_RECOVERY_SKIPPED")


class RetrievalRecovery(ToolStageDelegate):
	async def maybe_recover_retrieval(self, **kwargs) -> tuple[list, list[dict], list[dict]]:
		return await self._maybe_recover_retrieval(**kwargs)

	async def _maybe_recover_retrieval(
		self,
		*,
		query: str,
		tool_result_messages: list,
		tool_calls: list[dict],
		tools: list,
		mcp_context,
		business_id: str,
		request_filters: dict,
		active_tools,
		generic_help_query: bool,
		deadline: float,
	) -> tuple[list, list[dict], list[dict]]:
		return await maybe_recover_retrieval(
			self,
			query=query,
			tool_result_messages=tool_result_messages,
			tool_calls=tool_calls,
			tools=tools,
			mcp_context=mcp_context,
			business_id=business_id,
			request_filters=request_filters,
			active_tools=active_tools,
			generic_help_query=generic_help_query,
			deadline=deadline,
		)

	async def _attempt_retrieval_recovery(
		self,
		*,
		original_query: str,
		tools,
		mcp_context,
		called_tool_names: set,
		business_id: str,
		request_filters: dict,
		deadline: float,
		retrieval_tool_name: str,
	) -> tuple:
		return await attempt_retrieval_recovery(
			self,
			original_query=original_query,
			tools=tools,
			mcp_context=mcp_context,
			called_tool_names=called_tool_names,
			business_id=business_id,
			request_filters=request_filters,
			deadline=deadline,
			retrieval_tool_name=retrieval_tool_name,
		)

	@staticmethod
	def _are_all_results_empty(messages: list) -> bool:
		return are_all_results_empty(messages)

	async def _generate_alternative_queries(self, original_query: str, mcp_context) -> list:
		return await generate_alternative_queries(self, original_query, mcp_context)
