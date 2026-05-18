"""MongoDB checkpoint writer for long-term session summaries."""

import time
from types import SimpleNamespace
from typing import Any, Dict, List

from langchain_core.messages import BaseMessage, HumanMessage

from context_engine.memory.business_memory.business_memory_store import BusinessSummaryStore
from context_engine.models.mcp_context import MCPContext


class BusinessSummaryCheckpointWriter:
	"""Persists rolling summaries and recent messages to the CE summary store."""

	def __init__(
		self,
		summary_store: BusinessSummaryStore,
		*,
		mongo_persist_every_n_turns: int,
		mongo_keep_messages: int,
		mongo_retry_attempts: int,
		mongo_retry_backoff_seconds: float,
	) -> None:
		self.summary_store=summary_store
		self.mongo_persist_every_n_turns=mongo_persist_every_n_turns
		self.mongo_keep_messages=mongo_keep_messages
		self.mongo_retry_attempts=max(1, mongo_retry_attempts)
		self.mongo_retry_backoff_seconds=max(0.0, mongo_retry_backoff_seconds)

	def persist(
		self,
		mcp_context: MCPContext,
		total_turns: int,
		conversation_history: List[BaseMessage],
		rolling_summary: str = "",
	) -> Dict[str, Any]:
		"""Persist a business summary checkpoint when the session has reached cadence."""
		timings={}
		summary_persisted=False
		should_persist=(total_turns >= self.mongo_persist_every_n_turns)

		if should_persist:
			mongo_start=time.time()
			summary_to_store=rolling_summary if rolling_summary else "No summary available yet"
			recent_messages_for_restore=[]
			if conversation_history:
				keep_count=min(self.mongo_keep_messages, len(conversation_history))
				for msg in conversation_history[-keep_count:]:
					role="human" if isinstance(msg, HumanMessage) else "ai"
					content=getattr(msg, "content", "") or ""
					recent_messages_for_restore.append({"role": role, "content": content})

			summary_payload={
				"session_summary": summary_to_store,
				"session_id": mcp_context.session_id,
				"turn_count": total_turns,
				"recent_messages": recent_messages_for_restore,
			}
			summary_proxy=SimpleNamespace(
				request=mcp_context.request,
				session_id=mcp_context.session_id,
				response=summary_payload,
			)

			last_error=None
			for attempt in range(1, self.mongo_retry_attempts + 1):
				if self.summary_store.update_summaries(summary_proxy):
					timings["mongo_write_ms"]=(time.time() - mongo_start) * 1000
					summary_persisted=True
					break
				last_error="upsert_returned_false"
				if attempt < self.mongo_retry_attempts:
					time.sleep(self.mongo_retry_backoff_seconds)
			if not summary_persisted:
				timings["mongo_write_ms"]=(time.time() - mongo_start) * 1000
				raise RuntimeError(
					f"Mongo summary checkpoint failed after {self.mongo_retry_attempts} attempts: {last_error}"
				)
		else:
			timings["mongo_write_ms"]=0.0

		return {"timings": timings, "summary_persisted": summary_persisted}
