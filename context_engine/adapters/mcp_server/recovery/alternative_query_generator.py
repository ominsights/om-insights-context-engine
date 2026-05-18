"""LLM-backed alternative query generation for bounded retrieval recovery."""

import asyncio
import json

from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("mcp-client")


async def generate_alternative_queries(client, original_query: str, mcp_context) -> list:
	"""
	Generate 2-3 alternative search queries using the adapter's injected LLM.

	Uses conversation context and domain metadata to rephrase the same retrieval
	need without introducing a separate planner or multi-turn agent loop.
	"""
	from langchain_core.messages import HumanMessage, SystemMessage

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

	try:
		text = raw.strip()
		if text.startswith("```"):
			text = text.split("\n", 1)[-1]
		if text.endswith("```"):
			text = text.rsplit("```", 1)[0]
		alternatives = json.loads(text.strip())
		if isinstance(alternatives, list):
			return [str(item).strip() for item in alternatives[:3] if item and str(item).strip()]
	except (json.JSONDecodeError, ValueError):
		logger.warning(f"Failed to parse alternative queries: {raw[:200]}")

	return []
