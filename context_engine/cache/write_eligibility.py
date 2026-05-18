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

	response_lower = (public.response or "").lower()
	for phrase in UNCACHEABLE_FALLBACK_PHRASES:
		if phrase in response_lower:
			logger.debug(f"Cache interceptor: skip caching — fallback phrase: {phrase}")
			return False
	return True
