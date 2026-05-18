"""Detect whether MCP retrieval results are semantically empty."""

import json


def are_all_results_empty(messages: list) -> bool:
	"""
	Return True when all tool result messages are empty or unusable.

	Handles empty strings, structured search payloads with empty chunks,
	explicit failure payloads, and plain-text "no results" responses.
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

		try:
			parsed = json.loads(stripped)
			if isinstance(parsed, dict):
				if "raw_chunks" in parsed and not parsed["raw_chunks"]:
					continue
				if parsed.get("success") is False:
					continue
				data = parsed.get("data")
				if data is not None:
					if isinstance(data, dict) and "raw_chunks" in data and not data["raw_chunks"]:
						continue
					if not data:
						continue
			return False
		except (json.JSONDecodeError, TypeError):
			if len(stripped) > 20:
				return False

	return True
