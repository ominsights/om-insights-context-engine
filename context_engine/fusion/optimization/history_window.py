"""Adaptive history-window helpers for context optimization."""

from typing import Any, Tuple


FOLLOWUP_INDICATORS = frozenset(
	{
		"this",
		"that",
		"these",
		"those",
		"it",
		"them",
		"above",
		"previous",
		"earlier",
		"before",
		"next",
		"also",
		"another",
		"more",
		"further",
		"same",
		"similar",
		"again",
		"continue",
		"what about",
		"how about",
		"and the",
		"but what",
	}
)


def planned_message_count(query_type: str, chat_history_length: int, default_count: int) -> int:
	mapping = {
		"conversational": 2,
		"follow_up": 16,
		"comparative": 12,
		"analytical": 8,
		"generative": 8,
		"factual": 6,
	}
	target = mapping.get(str(query_type or "").lower())
	if target is None:
		return min(default_count, chat_history_length)
	return min(target, chat_history_length)


def heuristic_message_count(query: str, chat_history_length: int, default_count: int) -> Tuple[int, bool]:
	"""Dynamically adjust history window using a local follow-up heuristic."""
	if chat_history_length == 0:
		return 0, False

	query_lower = query.lower().strip()
	query_words = query_lower.split()
	word_count = len(query_words)
	is_followup = word_count <= 10 and any(indicator in query_lower for indicator in FOLLOWUP_INDICATORS)

	if is_followup:
		return min(16, chat_history_length), True
	if word_count >= 20:
		return min(6, chat_history_length), False
	return min(default_count, chat_history_length), False


def compute_adaptive_message_count(
	query: str,
	chat_history_length: int,
	default_count: int,
	context_strategy: Any | None = None,
) -> int:
	"""Use ContextPlan intent when available, with a local heuristic fallback."""
	heuristic_count, heuristic_followup = heuristic_message_count(query, chat_history_length, default_count)
	if not context_strategy:
		return heuristic_count

	query_type = str(getattr(context_strategy, "query_type", "") or "").lower()
	if not query_type or query_type == "unknown":
		return heuristic_count

	planned_count = planned_message_count(query_type, chat_history_length, default_count)
	if heuristic_followup and heuristic_count > planned_count:
		return heuristic_count
	return planned_count


def summary_budget_limit(max_tokens: int, adaptive_count: int, floor_tokens: int = 200) -> int:
	"""Shrink summary budget as retained raw history grows, with a configured floor."""
	if adaptive_count >= 12:
		pct = 0.06
	elif adaptive_count >= 8:
		pct = 0.10
	elif adaptive_count >= 4:
		pct = 0.16
	else:
		pct = 0.20
	return min(max_tokens, max(int(floor_tokens or 200), int(max_tokens * pct)))
