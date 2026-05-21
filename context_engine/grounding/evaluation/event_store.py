"""Internal eval-event storage implementations."""

import asyncio
from datetime import datetime
from typing import Any

from context_engine.grounding.evaluation.models import EvalEvent
from context_engine.grounding.evaluation.protocols import EvalEventStoreProtocol
from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("context-engine.eval")


class MongoEvalEventStore(EvalEventStoreProtocol):
	"""Writes evaluation events to the Context Engine MongoDB database."""

	def __init__(self, mongo_adapter: Any, collection_name: str = "eval_events", ttl_days: int = 90):
		self.mongo_adapter=mongo_adapter
		self.collection_name=collection_name
		self.ttl_days=max(1, int(ttl_days or 90))
		self._index_checked=False

	async def write_event(self, event: EvalEvent) -> bool:
		"""Insert a versioned eval event. Fail open on all storage errors."""
		try:
			await self._ensure_indexes()
			document=event.model_dump(mode="json")
			if isinstance(event.created_at, datetime):
				document["created_at"]=event.created_at
			inserted_id=await asyncio.to_thread(
				self.mongo_adapter.insert_one,
				self.collection_name,
				document,
			)
			return bool(inserted_id)
		except Exception as e:
			logger.warning(
				f"Eval event write failed open: {e}",
				event="eval_event_write_failed",
				event_name=getattr(event, "event_name", None),
				request_id=getattr(event, "request_id", None),
				business_id=getattr(event, "business_id", None),
				session_id=getattr(event, "session_id", None),
				error_type=type(e).__name__,
			)
			return False

	async def _ensure_indexes(self) -> None:
		if self._index_checked:
			return
		try:
			collection=getattr(self.mongo_adapter, "db", None)
			if collection is None:
				return
			expire_after_seconds=self.ttl_days * 24 * 60 * 60
			await asyncio.to_thread(
				collection[self.collection_name].create_index,
				[("created_at", 1)],
				expireAfterSeconds=expire_after_seconds,
				background=True,
			)
			await asyncio.to_thread(
				collection[self.collection_name].create_index,
				[("business_id", 1), ("created_at", -1)],
				background=True,
			)
			await asyncio.to_thread(
				collection[self.collection_name].create_index,
				[("request_id", 1)],
				background=True,
				sparse=True,
			)
			await asyncio.to_thread(
				collection[self.collection_name].create_index,
				[("grounding_type", 1), ("created_at", -1)],
				background=True,
			)
			self._index_checked=True
		except Exception as e:
			logger.warning(
				f"Eval event TTL index setup skipped: {e}",
				event="eval_event_index_setup_failed",
				collection=self.collection_name,
				error_type=type(e).__name__,
			)
