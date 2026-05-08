from typing import Dict, Any, List, Optional

from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("business-memory")


class BusinessSummaryStore:
	"""
	Long-term AI summary store for each business and data_type.

	Backed by any repository implementing MongoRepository (e.g., MongoDBAdapter).
	"""
	
	def __init__(self, repository: Any, collection_name: str = "longterm_summaries") -> None:
		"""
		:param repository: An implementation of MongoRepository (e.g., MongoDBAdapter).
		:param collection_name: Name of the collection/table to store summaries.
		"""
		self.repository=repository
		self.collection_name=collection_name
		
		logger.info(f"[BusinessSummaryStore] Initialized with repository={repository.__class__.__name__}, "
					f"collection={collection_name}")
	
	def get_summaries(
		self,
		business_id: str,
		data_type: str,
		session_id: str = None,
		user_id: Optional[str] = None,
	) -> Dict[str, Any]:
		"""
		Fetch summaries for a given business and data_type.
		
		Args:
			business_id: Business identifier
			data_type: Data type (general, sales, etc.)
			session_id: Optional session ID for session-specific summary
			
		Returns:
			Dictionary containing summary data, or empty dict if not found
		"""
		try:
			try:
				summaries=self.repository.get_summary(
					self.collection_name, business_id, data_type, session_id, user_id=user_id)
			except TypeError:
				summaries=self.repository.get_summary(self.collection_name, business_id, data_type, session_id)
			logger.info(
				f"[AI Summaries] Retrieved summary for {business_id}/{data_type}" + (
					f"/{user_id or 'nouser'}" if session_id else "") + (
					f"/{session_id}" if session_id else ""))
			return summaries
		except Exception as e:
			logger.warning(
				f"[AI Summaries] MongoDB unavailable, skipping business memory loading for {business_id}/{data_type}: {e}",
				extra={"degraded_mode": True, "component": "business_memory"})
			return {}
	
	def get_all_session_summaries(self, business_id: str, data_type: str) -> List[Dict[str, Any]]:
		"""
		Fetch all session summaries for a given business and data_type.
		
		Returns all session-level summary documents, useful for aggregating
		insights across multiple user sessions.
		
		Args:
			business_id: Business identifier
			data_type: Data type (general, sales, etc.)
			
		Returns:
			List of session summary documents
		"""
		try:
			summaries=self.repository.get_all_session_summaries(self.collection_name, business_id, data_type)
			logger.info(f"[AI Summaries] Retrieved {len(summaries)} session summaries for {business_id}/{data_type}")
			return summaries
		except Exception as e:
			logger.warning(
				f"[AI Summaries] MongoDB unavailable, skipping session summaries loading for {business_id}/{data_type}: {e}",
				extra={"degraded_mode": True, "component": "business_memory"})
			return []

	def get_recent_session_summaries(self, business_id: str, data_type: str, *, current_session_id: str = None,
									 user_id: Optional[str] = None, limit: int = 3) -> List[Dict[str, Any]]:
		"""
		Fetch a bounded cross-session summary slice for context loading.

		This is the production path for Step 5 cross-session context. It avoids
		loading raw messages or every session document into Python just to keep a
		few recent summaries.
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
				summaries=self.repository.aggregate(self.collection_name, pipeline)
			else:
				# Fallback for test doubles or alternate repositories.
				all_summaries=self.repository.get_all_session_summaries(self.collection_name, business_id, data_type)
				summaries=[s for s in all_summaries if s.get("session_id") and s.get("session_id") != current_session_id]
				if user_id:
					summaries=[s for s in summaries if s.get("user_id") == user_id]

				def _sort_key(session_doc):
					ts=session_doc.get("last_updated")
					if ts is None:
						return ""
					if hasattr(ts, "isoformat"):
						return ts.isoformat()
					return str(ts)

				summaries=sorted(summaries, key=_sort_key, reverse=True)[:capped_limit]

			logger.info(f"[AI Summaries] Retrieved {len(summaries)} recent cross-session summaries "
						f"for {business_id}/{data_type}")
			return summaries
		except Exception as e:
			logger.warning(
				f"[AI Summaries] MongoDB unavailable, skipping recent session summaries loading "
				f"for {business_id}/{data_type}: {e}",
				extra={"degraded_mode": True, "component": "business_memory"})
			return []
	
	def update_summaries(self, mcp_context: Any) -> bool:
		"""
		Write/merge user intent summaries per session after processing.
		
		This stores session-level summaries that capture user intent and information needs.
		Each session gets its own summary document that is updated every N turns.
		
		Continues processing with warning on MongoDB connection errors.
		"""
		try:
			business_id=mcp_context.request.business_id
			data_type=mcp_context.request.data_type
			user_id=getattr(mcp_context.request, "user_id", None)
			session_id=mcp_context.session_id
			new_memory=mcp_context.response  # expected to be a dict with user_intent_summary
			
			# Skip if response is not a dict (e.g., raw LLM text response)
			if not isinstance(new_memory, dict):
				logger.debug(f"[AI Summaries] Skipping summary update for {business_id}/{data_type}/{session_id}: "
							 f"response is not a dict (type: {type(new_memory).__name__})")
				return False
			
			# Add session_id to the summary document for per-session tracking
			summary_doc={"business_id": business_id, "data_type": data_type, "user_id": user_id,
						 "session_id": session_id, **new_memory
						 # Includes user_intent_summary, turn_count, last_updated
						 }
			
			success=self.repository.upsert_summary(self.collection_name, business_id, data_type, summary_doc)
			
			if success:
				logger.info(f"[AI Summaries] Upserted user intent summary for {business_id}/{data_type}/{session_id}",
							extra={"turn_count": new_memory.get("turn_count"),
								   "summary_length": len(new_memory.get("user_intent_summary", ""))})
				return True
			else:
				logger.error(f"[AI Summaries] Failed to upsert summaries for {business_id}/{data_type}/{session_id}")
				return False
		except Exception as e:
			logger.warning(f"[AI Summaries] MongoDB unavailable, skipping summary update: {e}",
						   extra={"degraded_mode": True, "component": "business_memory"})
			return False
