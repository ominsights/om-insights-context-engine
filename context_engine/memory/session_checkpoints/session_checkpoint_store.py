from typing import Any, Dict, List, Optional

from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("session-checkpoints")


class SessionCheckpointStore:
	"""
	Durable MongoDB store for per-session memory checkpoints.

	Each document is a checkpoint for one conversation session. Cross-session
	memory is a bounded read over other session checkpoints for the same
	business/user; it is not a separate aggregate record.

	Backed by any repository implementing MongoRepository (e.g., MongoDBAdapter).
	"""
	
	def __init__(self, repository: Any, collection_name: str = "session_memory_checkpoints") -> None:
		"""
		:param repository: An implementation of MongoRepository (e.g., MongoDBAdapter).
		:param collection_name: Name of the collection/table to store checkpoints.
		"""
		self.repository=repository
		self.collection_name=collection_name
		
		logger.info(f"[SessionCheckpointStore] Initialized with repository={repository.__class__.__name__}, "
					f"collection={collection_name}")
	
	def get_checkpoint(
		self,
		business_id: str,
		data_type: str,
		session_id: str = None,
		user_id: Optional[str] = None,
	) -> Dict[str, Any]:
		"""
		Fetch one session checkpoint for a given business/session.
		
		Args:
			business_id: Business identifier
			data_type: Data type (general, sales, etc.)
			session_id: Optional session ID for session-specific checkpoint
			
		Returns:
			Dictionary containing checkpoint data, or empty dict if not found
		"""
		try:
			try:
				checkpoint=self.repository.get_summary(
					self.collection_name, business_id, data_type, session_id, user_id=user_id)
			except TypeError:
				checkpoint=self.repository.get_summary(self.collection_name, business_id, data_type, session_id)
			logger.info(
				f"[Session Checkpoints] Retrieved checkpoint for {business_id}/{data_type}" + (
					f"/{user_id or 'nouser'}" if session_id else "") + (
					f"/{session_id}" if session_id else ""))
			return checkpoint
		except Exception as e:
			logger.warning(
				f"[Session Checkpoints] MongoDB unavailable, skipping checkpoint loading "
				f"for {business_id}/{data_type}: {e}",
				extra={"degraded_mode": True, "component": "session_checkpoints"})
			return {}
	
	def get_all_session_checkpoints(self, business_id: str, data_type: str) -> List[Dict[str, Any]]:
		"""
		Fetch all session checkpoints for a given business and data_type.
		
		Returns all session-level checkpoint documents. This is intended for
		test doubles and maintenance paths; production cross-session loading
		should use get_recent_cross_session_checkpoints().
		
		Args:
			business_id: Business identifier
			data_type: Data type (general, sales, etc.)
			
		Returns:
			List of session checkpoint documents
		"""
		try:
			checkpoints=self.repository.get_all_session_summaries(self.collection_name, business_id, data_type)
			logger.info(
				f"[Session Checkpoints] Retrieved {len(checkpoints)} session checkpoints for {business_id}/{data_type}")
			return checkpoints
		except Exception as e:
			logger.warning(
				f"[Session Checkpoints] MongoDB unavailable, skipping session checkpoint loading "
				f"for {business_id}/{data_type}: {e}",
				extra={"degraded_mode": True, "component": "session_checkpoints"})
			return []

	def get_recent_cross_session_checkpoints(
		self,
		business_id: str,
		data_type: str,
		*,
		current_session_id: str = None,
		user_id: Optional[str] = None,
		limit: int = 3,
	) -> List[Dict[str, Any]]:
		"""
		Fetch a bounded checkpoint slice for cross-session context loading.

		This is the production path for Step 5 cross-session context. It avoids
		loading raw messages or every session document into Python just to keep a
		few recent checkpoints.
		"""
		try:
			capped_limit=max(1, min(int(limit or 3), 10))
			match={"business_id": business_id, "data_type": data_type}
			if user_id:
				match["user_id"]=user_id
			session_filter={"$exists": True}
			if current_session_id:
				session_filter["$ne"]=current_session_id
			match["session_id"]=session_filter

			pipeline=[
				{"$match": match},
				{"$project": {"_id": 0, "session_id": 1, "session_summary": 1, "turn_count": 1,
							  "last_updated": 1}},
				{"$sort": {"last_updated": -1}},
				{"$limit": capped_limit},
			]

			if hasattr(self.repository, "aggregate"):
				checkpoints=self.repository.aggregate(self.collection_name, pipeline)
			else:
				# Fallback for test doubles or alternate repositories.
				all_checkpoints=self.repository.get_all_session_summaries(self.collection_name, business_id, data_type)
				checkpoints=[
					s for s in all_checkpoints
					if s.get("session_id") and s.get("session_id") != current_session_id
				]
				if user_id:
					checkpoints=[s for s in checkpoints if s.get("user_id") == user_id]

				def _sort_key(session_doc):
					ts=session_doc.get("last_updated")
					if ts is None:
						return ""
					if hasattr(ts, "isoformat"):
						return ts.isoformat()
					return str(ts)

				checkpoints=sorted(checkpoints, key=_sort_key, reverse=True)[:capped_limit]

			logger.info(f"[Session Checkpoints] Retrieved {len(checkpoints)} recent cross-session checkpoints "
						f"for {business_id}/{data_type}")
			return checkpoints
		except Exception as e:
			logger.warning(
				f"[Session Checkpoints] MongoDB unavailable, skipping recent cross-session checkpoints loading "
				f"for {business_id}/{data_type}: {e}",
				extra={"degraded_mode": True, "component": "session_checkpoints"})
			return []
	
	def upsert_checkpoint(self, mcp_context: Any) -> bool:
		"""
		Write/merge one durable checkpoint for a session after processing.
		
		Each session gets its own checkpoint document containing the rolling
		summary, recent restore messages, turn count, and scope metadata.
		
		Continues processing with warning on MongoDB connection errors.
		"""
		try:
			business_id=mcp_context.request.business_id
			data_type=mcp_context.request.data_type
			user_id=getattr(mcp_context.request, "user_id", None)
			session_id=mcp_context.session_id
			checkpoint_payload=mcp_context.response

			if not session_id:
				logger.debug(
					f"[Session Checkpoints] Skipping checkpoint update for {business_id}/{data_type}: "
					"session_id is required for durable session checkpoints")
				return False
			
			# Skip if response is not a dict (e.g., raw LLM text response)
			if not isinstance(checkpoint_payload, dict):
				logger.debug(
					f"[Session Checkpoints] Skipping checkpoint update for {business_id}/{data_type}/{session_id}: "
					f"response is not a dict (type: {type(checkpoint_payload).__name__})")
				return False
			
			checkpoint_doc={
				"business_id": business_id,
				"data_type": data_type,
				"user_id": user_id,
				"session_id": session_id,
				**checkpoint_payload,
			}
			
			success=self.repository.upsert_summary(self.collection_name, business_id, data_type, checkpoint_doc)
			
			if success:
				logger.info(
					f"[Session Checkpoints] Upserted checkpoint for {business_id}/{data_type}/{session_id}",
					extra={"turn_count": checkpoint_payload.get("turn_count"),
						   "summary_length": len(checkpoint_payload.get("session_summary", ""))})
				return True
			else:
				logger.error(
					f"[Session Checkpoints] Failed to upsert checkpoint for {business_id}/{data_type}/{session_id}")
				return False
		except Exception as e:
			logger.warning(f"[Session Checkpoints] MongoDB unavailable, skipping checkpoint update: {e}",
						   extra={"degraded_mode": True, "component": "session_checkpoints"})
			return False
