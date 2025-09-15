from typing import List, Dict
import logging

from context_engine.memory.business_memory.business_memory_store import BusinessSummaryStore
from context_engine.models.mcp_request import MCPRequest

logger = logging.getLogger(__name__)


class ResourceLoader:
    """
    Dynamically loads context-specific resources (static FAQs, glossary, policies, etc.)
    and dynamic resources (AI summaries, DB insights).

    Uses BusinessSummaryStore + MongoDB-backed static resources.
    """

    def __init__(self, summary_store: BusinessSummaryStore, repository, collection_name: str = "static_resources"):
        """
        :param summary_store: BusinessSummaryStore (long-term summaries)
        :param repository: Repository (e.g., MongoDBAdapter)
        :param static_collection: Collection/table for static resources
        """
        self.summary_store = summary_store
        self.repository = repository
        self.static_collection = collection_name

    def _get_static_resources(self, business_id: str) -> List[Dict]:
        """
        Fetch static resources (FAQs, rules, etc.) for a given business_id.
        Falls back to 'global' if nothing is found.
        """
        doc = self.repository.find_one(
            self.static_collection,
            {"business_id": business_id, "resource_type": "faq"}
        )

        if not doc:
            logger.info(f"[StaticResources] No business-level resources for {business_id}, checking global fallback")
            doc = self.repository.find_one(
                self.static_collection,
                {"business_id": "global", "resource_type": "faq"}
            )

        return doc.get("faqs", []) if doc else []

    def load_resources(self, request: MCPRequest) -> List[Dict]:
        resources: List[Dict] = []

        # 1. Static FAQs (from Mongo)
        resources += self._get_static_resources(request.business_id)

        # 2. Long-Term Summaries (AI-generated insights from BusinessSummaryStore)
        #TODO: Think about it on how to handle the long-term summaries with a summarizer agent, discuss with Chintu and finalize it.
        # ai_summaries = self.summary_store.get_summaries(
        #     business_id=request.business_id,
        #     data_type=request.data_type.lower()
        # )
        # for key, value in ai_summaries.items():
        #     resources.append({
        #         "name": f"summary-{key}",
        #         "content": value
        #     })

        # 3. Future extensibility (entity-aware lookups, S3, policies, etc.)
        # Example:
        # if "region" in request.entities:
        #     resources.append({
        #         "name": "regional-policy",
        #         "content": f"Region-specific tax rules may apply for: {request.entities['region']}"
        #     })

        return resources