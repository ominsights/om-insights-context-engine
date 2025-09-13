from typing import Dict
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


class BusinessSummaryStore:
    """
    Long-term AI summary store for each business and data_type.

    Backed by any repository implementing MongoRepository (e.g., MongoDBAdapter).
    """

    def __init__(self, repository, collection_name: str = "longterm_summaries"):
        """
        :param repository: An implementation of MongoRepository (e.g., MongoDBAdapter).
        :param collection_name: Name of the collection/table to store summaries.
        """
        self.repository = repository
        self.collection_name = collection_name

        logger.info(f"[BusinessSummaryStore] Initialized with repository={repository.__class__.__name__}, "
                    f"collection={collection_name}")

    def get_summaries(self, business_id: str, data_type: str) -> Dict[str, str]:
        """
        Fetch summaries for a given business and data_type.
        """
        summaries = self.repository.get_summary(self.collection_name, business_id, data_type)
        logger.info(f"[AI Summaries] Retrieved {len(summaries)} items for {business_id}/{data_type}")
        return summaries

    def update_summaries(self, mcp_context) -> None:
        """
        Write/merge summaries after processing (e.g., after summarizer agent runs).
        """
        business_id = mcp_context.request.business_id
        data_type = mcp_context.request.data_type
        new_memory = mcp_context.response  # expected to be a dict of summaries

        success = self.repository.upsert_summary(
            self.collection_name,
            business_id,
            data_type,
            new_memory,
        )

        if success:
            logger.info(f"[AI Summaries] Upserted summaries for {business_id}/{data_type}")
        else:
            logger.error(f"[AI Summaries] Failed to upsert summaries for {business_id}/{data_type}")