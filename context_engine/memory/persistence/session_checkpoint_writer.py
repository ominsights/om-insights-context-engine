"""MongoDB checkpoint writer for durable session-memory snapshots."""

import time
from types import SimpleNamespace
from typing import Any, Dict, List

from langchain_core.messages import BaseMessage, HumanMessage

from context_engine.memory.session_checkpoints.session_checkpoint_store import SessionCheckpointStore
from context_engine.models.mcp_context import MCPContext


class SessionCheckpointWriter:
	"""Persists rolling summaries and recent messages to the CE checkpoint store."""

	def __init__(
		self,
		session_checkpoint_store: SessionCheckpointStore,
		*,
		mongo_persist_every_n_turns: int,
		mongo_keep_messages: int,
		mongo_retry_attempts: int,
		mongo_retry_backoff_seconds: float,
	) -> None:
		self.session_checkpoint_store=session_checkpoint_store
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
		scope_ledger: List[Dict[str, Any]] | None = None,
	) -> Dict[str, Any]:
		"""Persist a durable session checkpoint when the session has reached cadence."""
		timings={}
		checkpoint_persisted=False
		should_persist=(total_turns >= self.mongo_persist_every_n_turns)

		if should_persist:
			mongo_start=time.time()
			checkpoint_summary=rolling_summary if rolling_summary else "No summary available yet"
			recent_messages_for_restore=[]
			if conversation_history:
				keep_count=min(self.mongo_keep_messages, len(conversation_history))
				for msg in conversation_history[-keep_count:]:
					role="human" if isinstance(msg, HumanMessage) else "ai"
					content=getattr(msg, "content", "") or ""
					meta=dict(getattr(msg, "additional_kwargs", {}) or {}).get("ce_meta") or {}
					recent_messages_for_restore.append({"role": role, "content": content, "meta": meta})

			checkpoint_payload={
				"session_summary": checkpoint_summary,
				"session_id": mcp_context.session_id,
				"turn_count": total_turns,
				"recent_messages": recent_messages_for_restore,
				"scope_ledger": list(scope_ledger or []),
			}
			checkpoint_context=SimpleNamespace(
				request=mcp_context.request,
				session_id=mcp_context.session_id,
				response=checkpoint_payload,
			)

			last_error=None
			for attempt in range(1, self.mongo_retry_attempts + 1):
				if self.session_checkpoint_store.upsert_checkpoint(checkpoint_context):
					timings["mongo_write_ms"]=(time.time() - mongo_start) * 1000
					checkpoint_persisted=True
					break
				last_error="upsert_returned_false"
				if attempt < self.mongo_retry_attempts:
					time.sleep(self.mongo_retry_backoff_seconds)
			if not checkpoint_persisted:
				timings["mongo_write_ms"]=(time.time() - mongo_start) * 1000
				raise RuntimeError(
					f"Mongo session checkpoint failed after {self.mongo_retry_attempts} attempts: {last_error}"
				)
		else:
			timings["mongo_write_ms"]=0.0

		return {"timings": timings, "session_checkpoint_persisted": checkpoint_persisted}
