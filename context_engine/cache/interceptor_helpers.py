"""Small helpers used by the response-cache interceptor."""

import asyncio

from context_engine.models.mcp_response import InternalResponseBundle
from context_engine.models.request import Request
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("cache-interceptor")

FALLBACK_PHRASES = (
	"please upload", "please ensure that the documents", "please provide",
	"i will need to review", "could not find a relevant document", "unable to access",
	"i need to analyze the specific document",
)


async def inject_recent_messages(*, request: Request, session_store) -> None:
	"""Inject recent user messages into request.metadata for context-aware session cache."""
	if not session_store or not request.session_id:
		return
	try:
		context = await asyncio.to_thread(
			session_store.load_context,
			business_id=request.business_id,
			session_id=request.session_id,
			user_id=request.user_id,
		)
		if context and hasattr(context, "history"):
			user_msgs = [
				msg.content
				for msg in (context.history or [])
				if getattr(msg, "role", "") == "user"
			]
			if user_msgs:
				if not request.metadata:
					request.metadata = {}
				request.metadata["recent_user_messages"] = user_msgs[-2:]
	except Exception as e:
		logger.debug(f"Could not inject recent messages for session cache: {e}")


def should_cache(result: InternalResponseBundle) -> bool:
	"""Return whether a response is safe to write into the response cache."""
	if not result or not getattr(result, "public", None):
		return False
	public = result.public
	if getattr(public, "tool_error", False):
		return False

	response_lower = (public.response or "").lower()
	for phrase in FALLBACK_PHRASES:
		if phrase in response_lower:
			logger.debug(f"Cache interceptor: skip caching — fallback phrase: {phrase}")
			return False
	return True
