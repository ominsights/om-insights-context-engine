"""Backward-compatible alias for pre-load context planning."""

from context_engine.models.context_strategy import ContextPlan


class ContextNeeds(ContextPlan):
	"""Deprecated name kept for existing callers while ContextPlan rolls out."""

	pass
