# 🧠 Custom Memory Stores
#
# The business_memory_store.py file serves as an abstraction layer for integrating various memory storage solutions, providing flexibility and adaptability in managing session memory.
#
# Key Responsibilities:
#   • Abstraction of Memory Stores: Provides a unified interface for interacting with different memory storage backends, such as DynamoDB, MongoDB, Redis, and Pinecone. This abstraction allows the system to switch between different storage solutions without altering the core application logic.
#   • Support for Diverse Storage Options:
#     • DynamoDB: Offers a serverless and low-latency option for scalable memory storage.
#     • MongoDB: Provides a flexible document model, ideal for storing complex data structures.
#     • Redis: Acts as a fast, TTL-based cache, suitable for temporary storage and quick access.
#     • Pinecone / Vector Store: Enables semantic chunk memory, facilitating advanced search and retrieval based on semantic similarity.
#   • Flexibility and Extensibility: The adapter design allows for easy integration of additional storage solutions as needed, ensuring that the system can evolve with changing requirements.
#
# Future Enhancements:
#   • Dynamic Backend Selection: Implement logic to dynamically select the most appropriate memory store based on session requirements or data characteristics.
#   • Enhanced Caching Strategies: Develop advanced caching strategies to optimize memory usage and access times across different storage backends.
#   • Monitoring and Analytics: Integrate monitoring tools to track memory usage patterns and performance metrics, aiding in optimization and troubleshooting.
#   • Pluggable Storage Modules: Allow for the addition of custom storage modules, enabling businesses to tailor memory management to their specific needs and infrastructure.
# context_engine/memory/business_memory_store.py

from typing import Dict
import logging

logger = logging.getLogger(__name__)

class BusinessSummaryStore:
    """
    Long-term AI summary store for each business and data_type.

    Backed by DynamoDB, MongoDB, or a JSON file (mocked here).
    """

    def __init__(self):
        # Mock: In-memory store; replace with real DB calls later
        self._store = {
            ("smb_001", "sales"): {
                "monthly_sales_summary": "In March 2024, total revenue increased by 18% compared to February.",
                "top_selling_product": "Product A accounted for 40% of total GMV.",
            },
            ("smb_001", "inventory"): {
                "stock_alerts": "3 SKUs fell below reorder threshold.",
                "warehouse_utilization": "Delhi warehouse is at 85% capacity.",
            },
        }

    def get_summaries(self, business_id: str, data_type: str) -> Dict[str, str]:
        key = (business_id, data_type)
        summaries = self._store.get(key, {})
        logger.info(f"[AI Summaries] Retrieved {len(summaries)} items for {business_id}/{data_type}")
        return summaries

    def update_summaries(self, mcp_context) -> None:
        """
        Optionally write new summaries after processing (e.g., after summarizer agent runs)
        """
        key = (mcp_context.request.business_id, mcp_context.request.data_type)
        existing = self._store.get(key, {})
        existing.update(mcp_context.memory)  # merge back if memory is enhanced
        self._store[key] = existing
        logger.info(f"[AI Summaries] Updated summaries for {key}")