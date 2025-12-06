from typing import List, Dict, Any
import logging

from context_engine.memory.business_memory.business_memory_store import BusinessSummaryStore
from context_engine.models.request import Request

logger = logging.getLogger(__name__)


class ResourceLoader:
    """
    Dynamically loads context-specific resources (static FAQs, glossary, policies, etc.)
    and dynamic resources (AI summaries, DB insights).

    Uses BusinessSummaryStore + MongoDB-backed static resources.
    """

    def __init__(self, summary_store: BusinessSummaryStore, repository: Any, collection_name: str = "static_resources") -> None:
        """
        :param summary_store: BusinessSummaryStore (long-term summaries)
        :param repository: Repository (e.g., MongoDBAdapter)
        :param static_collection: Collection/table for static resources
        """
        self.summary_store = summary_store
        self.repository = repository
        self.static_collection = collection_name

    def _get_static_resources(self, business_id: str) -> List[Dict[str, Any]]:
        """
        Fetch static resources (FAQs, rules, etc.) for a given business_id.
        Falls back to 'global' if nothing is found.
        """
        document = self.repository.find_one(
            self.static_collection,
            {"business_id": business_id, "resource_type": "faq"}
        )

        if not document:
            logger.info(f"[StaticResources] No business-level resources for {business_id}, checking global fallback")
            document = self.repository.find_one(
                self.static_collection,
                {"business_id": "global", "resource_type": "faq"}
            )

        return document.get("faqs", []) if document else []

    def load_resources(self, request: Request) -> List[Dict[str, Any]]:
        resources: List[Dict[str, Any]] = []

        # 1. Static FAQs (from Mongo)
        resources += self._get_static_resources(request.business_id)

        # TODO: Future extensibility for long-term summaries, entity-aware lookups, S3, policies, etc.
        # Requires discussion on summarizer agent integration strategy

        return resources