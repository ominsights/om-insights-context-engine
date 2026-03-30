import time
from typing import List, Dict, Any, Optional, Tuple

from shared_layer.logging import StructuredLogger

from context_engine.memory.business_memory.business_memory_store import BusinessSummaryStore
from context_engine.models.request import Request

logger = StructuredLogger.get_logger("resource-loader")

# In-memory cache for static resources (avoids redundant MongoDB queries)
# Key: business_id, Value: (resources, timestamp)
_resource_cache: Dict[str, Tuple[List[Dict[str, Any]], float]] = {}
_CACHE_TTL_SECONDS = 300  # 5 minutes


class ResourceLoader:
    """
    Dynamically loads context-specific resources (static FAQs, glossary, policies, etc.)
    and dynamic resources (AI summaries, DB insights).

    Uses BusinessSummaryStore + MongoDB-backed static resources.
    Caches results in-memory to avoid redundant MongoDB queries (was hitting
    MongoDB twice per request for an empty collection — pure waste).
    """

    def __init__(self, repository: Any, collection_name: str = "static_resources") -> None:
        """
        :param repository: Repository (e.g., MongoDBAdapter)
        :param static_collection: Collection/table for static resources
        """
        self.repository = repository
        self.static_collection = collection_name

    def _get_static_resources(self, business_id: str) -> List[Dict[str, Any]]:
        """
        Fetch static resources (FAQs, rules, etc.) for a given business_id.
        Falls back to 'global' if nothing is found.
        Uses in-memory cache with 5-minute TTL to avoid redundant MongoDB queries.
        """
        now = time.time()

        # Check in-memory cache first
        if business_id in _resource_cache:
            cached_resources, cached_at = _resource_cache[business_id]
            if now - cached_at < _CACHE_TTL_SECONDS:
                return cached_resources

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

        resources = document.get("faqs", []) if document else []

        # Cache the result (even empty results — that's the common case)
        _resource_cache[business_id] = (resources, now)

        return resources

    def load_resources(self,  business_id: str) -> List[Dict[str, Any]]:
        resources: List[Dict[str, Any]] = []

        # 1. Static FAQs (from Mongo)
        resources += self._get_static_resources(business_id)

        return resources