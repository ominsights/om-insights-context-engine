# context_engine/resources/resource_loader.py

from typing import List, Dict
from context_engine.models.mcp_request import MCPRequest
from shared_layer.repository.dynamo_repository import DynamoRepository  # optional
from context_engine.memory.business_memory_store import BusinessSummaryStore

class ResourceLoader:
    """
    Dynamically loads context-specific resources (textbook data) for the LLM
    based on business ID, data type, and optionally intent/entities.

    Mixes static resources (FAQs, glossary) with dynamic ones (AI summaries, DB insights).
    """

    def __init__(self, summary_store: BusinessSummaryStore, faq_store: Dict[str, List[Dict]] = None):
        self.summary_store = summary_store
        self.faq_store = faq_store or self._load_static_faqs()

    def _load_static_faqs(self) -> Dict[str, List[Dict]]:
        # Static startup-loaded FAQs per business
        return {
            "smb_001": [
                {"name": "faq-returns", "content": "Returns must be processed within 7 days..."},
                {"name": "faq-discounts", "content": "Discounts apply only to prepaid orders..."}
            ],
            "global": [
                {"name": "formatting-rules", "content": "Always return numbers in INR..."},
            ]
        }

    def load_resources(self, request: MCPRequest) -> List[Dict]:
        resources = []

        # 1. Static FAQs (business-level)
        if request.business_id in self.faq_store:
            resources += self.faq_store[request.business_id]
        resources += self.faq_store.get("global", [])

        # 2. Long-Term Summaries (e.g., from AI-generated insights)
        ai_summaries = self.summary_store.get_summaries(
            business_id=request.business_id,
            data_type=request.data_type.lower()
        )
        for key, value in ai_summaries.items():
            resources.append({
                "name": f"summary-{key}",
                "content": value
            })

        # 3. Entity-Aware DB Lookups (optional)
        # if "region" in request.entities:
        #     resources.append({
        #         "name": "regional-policy",
        #         "content": f"Region-specific tax rules may apply for: {request.entities['region']}"
        #     })

        # 4. Future: S3 Policies or PDF Excerpts
        # if request.business_id in self.s3_config:
        #     content = s3_adapter.load_text_file(...)
        #     resources.append({"name": "policy", "content": content})

        return resources