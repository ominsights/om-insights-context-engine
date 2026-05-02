"""Helpers for logging user-provided text without persisting raw payloads."""

import hashlib
from typing import Any, Iterable


def text_log_meta(prefix: str, value: Any) -> dict:
	"""Return hash and length metadata for potentially sensitive text."""
	text = str(value or "")
	return {
		f"{prefix}_hash": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
		f"{prefix}_length": len(text),
	}


def query_log_meta(query: Any) -> dict:
	"""Return safe observability fields for a query."""
	text = str(query or "")
	return {
		**text_log_meta("query", text),
		"query_token_est": max(1, len(text) // 4),
	}


def text_list_log_meta(prefix: str, values: Iterable[Any]) -> dict:
	"""Return count and hashes for a list of sensitive text values."""
	items = [str(value or "") for value in (values or [])]
	return {
		f"{prefix}_count": len(items),
		f"{prefix}_hashes": [hashlib.sha256(item.encode("utf-8")).hexdigest()[:16] for item in items],
	}
