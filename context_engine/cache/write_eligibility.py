"""Response-cache write eligibility checks."""

from context_engine.models.mcp_response import InternalResponseBundle
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("cache-interceptor")

UNCACHEABLE_FALLBACK_PHRASES = (
	"please upload", "please ensure that the documents", "please provide",
	"i will need to review", "could not find a relevant document", "unable to access",
	"i need to analyze the specific document",
)


def is_response_cacheable(result: InternalResponseBundle) -> bool:
	"""Return whether a response is safe to write into the response cache."""
	if not result or not getattr(result, "public", None):
		return False
	public = result.public
	if getattr(public, "tool_error", False):
		return False
	if _selected_record_memory_degraded(public.context_strategy):
		logger.debug("Cache interceptor: skip caching — selected-record memory was not hydrated")
		return False

	response_lower = (public.response or "").lower()
	for phrase in UNCACHEABLE_FALLBACK_PHRASES:
		if phrase in response_lower:
			logger.debug(f"Cache interceptor: skip caching — fallback phrase: {phrase}")
			return False
	return True


def _selected_record_memory_degraded(context_strategy: dict | None) -> bool:
	"""Return True when a record-scoped answer lacked the expected hot packet."""

	if not isinstance(context_strategy, dict):
		return False
	actual = context_strategy.get("actual") if isinstance(context_strategy.get("actual"), dict) else {}
	if actual.get("scope_mode") not in {"record", "empty_record"}:
		return False
	if not actual.get("record_context_hash"):
		return False
	return actual.get("record_context_memory_status") in {
		"disabled",
		"miss",
		"missing_identity",
		"stale_or_mismatch",
		"missing_record_scope",
		"request_without_hash",
		"too_large",
	}
