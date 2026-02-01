from typing import Dict, Any, List

from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("business-memory")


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
        self.repository = repository
        self.collection_name = collection_name

        logger.info(f"[BusinessSummaryStore] Initialized with repository={repository.__class__.__name__}, "
                    f"collection={collection_name}")

    def get_summaries(self, business_id: str, data_type: str, session_id: str = None) -> Dict[str, Any]:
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
            summaries = self.repository.get_summary(self.collection_name, business_id, data_type, session_id)
            logger.info(f"[AI Summaries] Retrieved summary for {business_id}/{data_type}" + 
                       (f"/{session_id}" if session_id else ""))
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
            summaries = self.repository.get_all_session_summaries(
                self.collection_name, business_id, data_type
            )
            logger.info(f"[AI Summaries] Retrieved {len(summaries)} session summaries for {business_id}/{data_type}")
            return summaries
        except Exception as e:
            logger.warning(
                f"[AI Summaries] MongoDB unavailable, skipping session summaries loading for {business_id}/{data_type}: {e}",
                extra={"degraded_mode": True, "component": "business_memory"})
            return []

    def update_summaries(self, mcp_context: Any) -> None:
        """
        Write/merge user intent summaries per session after processing.
        
        This stores session-level summaries that capture user intent and information needs.
        Each session gets its own summary document that is updated every N turns.
        
        Continues processing with warning on MongoDB connection errors.
        """
        try:
            business_id = mcp_context.request.business_id
            data_type = mcp_context.request.data_type
            session_id = mcp_context.session_id
            new_memory = mcp_context.response  # expected to be a dict with user_intent_summary
            
            # Skip if response is not a dict (e.g., raw LLM text response)
            if not isinstance(new_memory, dict):
                logger.debug(f"[AI Summaries] Skipping summary update for {business_id}/{data_type}/{session_id}: "
                             f"response is not a dict (type: {type(new_memory).__name__})")
                return
            
            # Add session_id to the summary document for per-session tracking
            summary_doc = {
                "business_id": business_id,
                "data_type": data_type,
                "session_id": session_id,
                **new_memory  # Includes user_intent_summary, turn_count, last_updated
            }
            
            success = self.repository.upsert_summary(
                self.collection_name, 
                business_id, 
                data_type, 
                summary_doc
            )

            if success:
                logger.info(f"[AI Summaries] Upserted user intent summary for {business_id}/{data_type}/{session_id}",
                           extra={"turn_count": new_memory.get("turn_count"), 
                                  "summary_length": len(new_memory.get("user_intent_summary", ""))})
            else:
                logger.error(f"[AI Summaries] Failed to upsert summaries for {business_id}/{data_type}/{session_id}")
        except Exception as e:
            logger.warning(f"[AI Summaries] MongoDB unavailable, skipping summary update: {e}",
                extra={"degraded_mode": True, "component": "business_memory"})
