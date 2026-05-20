"""Request enrichment for response-cache lookups."""

import asyncio

from context_engine.models.request import Request
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("cache-interceptor")


async def inject_recent_messages(*, request: Request, session_store) -> None:
	"""Inject recent user messages into request metadata for session-cache matching."""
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
				if str(getattr(msg, "role", "") or "").lower() in {"user", "human"}
			]
			if user_msgs:
				if not request.metadata:
					request.metadata = {}
				request.metadata["recent_user_messages"] = user_msgs[-2:]
	except Exception as e:
		logger.debug(f"Could not inject recent messages for session cache: {e}")
