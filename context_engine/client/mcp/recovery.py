"""Retrieval recovery helpers for MCPClient."""

import asyncio
import json
import uuid

from context_engine.observability.safe_payloads import query_log_meta, text_list_log_meta, text_log_meta
from shared_layer.logging import StructuredLogger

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
	"""Attempt the bounded single-turn retrieval recovery path when selected tools returned no evidence."""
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
) -> tuple:
	"""Run one bounded recovery attempt when selected tools returned no evidence."""
	warnings = []

	# Step 1: If the retrieval tool wasn't even tried, try it with the original query first
	if retrieval_tool_name not in called_tool_names:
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
			warnings.append({
				"code": "RETRIEVAL_RECOVERY_SKIPPED",
				"message": "Retrieval recovery skipped before original-query fallback because the request deadline was nearly exhausted",
				"stage": "tool_execution",
				"severity": "warning",
			})
			return [], [], warnings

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

		# Check if original query found something
		has_results = not are_all_results_empty(original_results)

		if has_results:
			warnings.append({
				"code": "TOOL_FALLBACK_USED",
				"message": f"Original tools returned empty; retrieval tool '{retrieval_tool_name}' found results",
				"stage": "tool_execution",
				"severity": "info",
			})
			return original_results, original_call, warnings

	# Step 2: Generate alternative queries using the LLM client
	# Reuse the language_model_client already injected into MCPClient
	generation_timeout = client._bounded_timeout(deadline, client.recovery_generation_timeout_seconds, min_required=0.5)
	if generation_timeout is None:
		warnings.append({
			"code": "RETRIEVAL_RECOVERY_SKIPPED",
			"message": "Retrieval recovery skipped before alternative generation because the request deadline was nearly exhausted",
			"stage": "tool_execution",
			"severity": "warning",
		})
		return [], [], warnings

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
		warnings.append({
			"code": "RETRIEVAL_RECOVERY_FAILED",
			"message": "Could not generate alternative queries",
			"stage": "tool_execution",
			"severity": "warning",
		})
		return [], [], warnings

	if not alternatives:
		return [], [], warnings

	logger.info(
		f"Retrieval recovery: trying {len(alternatives)} alternative queries",
		extra={"business_id": business_id, **query_log_meta(original_query), **text_list_log_meta("alternative_query", alternatives)},
	)

	# Step 3: Execute the retrieval tool with each alternative in parallel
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

	# Step 4: Check if any alternative found results
	non_empty = [
		(msg, call) for msg, call in zip(recovery_results, recovery_calls)
		if not are_all_results_empty([msg])
	]

	if non_empty:
		# Return the best results (first non-empty -- they're already relevance-sorted by MCP)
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

	# Recovery found nothing either -- return empty, LLM will respond honestly
	warnings.append({
		"code": "RETRIEVAL_RECOVERY_EXHAUSTED",
		"message": f"Tried {len(alternatives)} alternative queries, none found results",
		"stage": "tool_execution",
		"severity": "warning",
	})
	return [], [], warnings


def are_all_results_empty(messages: list) -> bool:
	"""
	Check if all tool result messages are semantically empty.

	Handles multiple result formats:
	- Empty/null/whitespace strings
	- JSON with empty raw_chunks: {"success": true, "data": {"raw_chunks": []}}
	- Error responses: {"success": false, ...}
	- Plain text "No results found" variants

	Returns True if ALL messages are empty/useless. Returns False if
	any message has meaningful content.
	"""
	if not messages:
		return True

	trivial_values = {"", "{}", "null", "None", "No results found", "[]"}

	for msg in messages:
		content = getattr(msg, "content", None)
		if not content or not content.strip():
			continue

		stripped = content.strip()
		if stripped in trivial_values:
			continue

		# Try parsing as JSON to check for semantically empty payloads
		try:
			parsed = json.loads(stripped)
			if isinstance(parsed, dict):
				# Check for empty raw_chunks (search returned nothing)
				if "raw_chunks" in parsed and not parsed["raw_chunks"]:
					continue
				# Check for explicit failure
				if parsed.get("success") is False:
					continue
				# Check for empty data
				data = parsed.get("data")
				if data is not None:
					if isinstance(data, dict) and "raw_chunks" in data and not data["raw_chunks"]:
						continue
					if not data:
						continue
			# If we got here, the JSON has real content
			return False
		except (json.JSONDecodeError, TypeError):
			# Not JSON -- if it's a non-trivial string, it has content
			if len(stripped) > 20:
				return False

	return True


async def generate_alternative_queries(client, original_query: str, mcp_context) -> list:
	"""
	Generate 2-3 alternative search queries using the LLM.

	Uses conversation context (summary + domain) to generate smarter
	alternatives -- not just synonyms, but contextually relevant rephrasing.

	Returns a list of alternative query strings (max 3).
	"""
	from langchain_core.messages import SystemMessage, HumanMessage

	summary = getattr(mcp_context, "summary_memory", "") or ""
	domain = getattr(mcp_context.request, "domain", "all") or "all"

	system_prompt = (
		"You generate alternative search queries when the original search returned no results. "
		"Your alternatives should use different terminology, broader terms, or related concepts "
		"that might match the same information in professional documents.\n\n"
		"RULES:\n"
		"- Generate exactly 3 alternatives\n"
		"- Each should approach the topic from a different angle\n"
		"- Use professional vocabulary appropriate for the domain\n"
		"- Keep each alternative concise (under 15 words)\n"
		"- Do NOT repeat the original query\n\n"
		"Respond with ONLY a JSON array of strings, no explanation:\n"
		'["alternative 1", "alternative 2", "alternative 3"]'
	)

	context_parts = [f"Original query that returned no results: \"{original_query}\""]
	if summary:
		context_parts.append(f"Session context: {summary[:500]}")
	if domain and domain != "all":
		context_parts.append(f"Professional domain: {domain}")

	messages = [
		SystemMessage(content=system_prompt),
		HumanMessage(content="\n".join(context_parts)),
	]

	response = await asyncio.to_thread(client.language_model_client.invoke, messages)
	raw = getattr(response, "content", "") or ""

	# Parse JSON array
	try:
		text = raw.strip()
		if text.startswith("```"):
			text = text.split("\n", 1)[-1]
		if text.endswith("```"):
			text = text.rsplit("```", 1)[0]
		alternatives = json.loads(text.strip())
		if isinstance(alternatives, list):
			return [str(a).strip() for a in alternatives[:3] if a and str(a).strip()]
	except (json.JSONDecodeError, ValueError):
		logger.warning(f"Failed to parse alternative queries: {raw[:200]}")

	return []


class RecoveryMixin:
	async def _maybe_recover_retrieval(self, *, query: str, tool_result_messages: list, tool_calls: list[dict],
									   tools: list, mcp_context, business_id: str, request_filters: dict,
									   active_tools, generic_help_query: bool, deadline: float) -> tuple[list, list[dict], list[dict]]:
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

	async def _attempt_retrieval_recovery(self, *, original_query: str, tools, mcp_context,
										   called_tool_names: set, business_id: str,
										   request_filters: dict, deadline: float,
										   retrieval_tool_name: str) -> tuple:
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
