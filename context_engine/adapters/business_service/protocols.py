"""Business Service capability contracts.

Used by: ParallelContextLoader, DefaultPostLLMExecutor
Implemented by: BusinessServiceKnowledgeBaseClient
Wired in: ContextLoadingContainer, ConversationalQueryContainer, ContextEngineContainer
"""

from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

__all__ = [
    "KnowledgeBaseClientProtocol",
    "KnowledgeBaseContextClientProtocol",
    "KnowledgeBaseUsageTrackerProtocol",
]


@runtime_checkable
class KnowledgeBaseContextClientProtocol(Protocol):
    """Loads Business Service-owned Knowledge Base entries for CE context."""

    async def load_kb_entries(
        self,
        business_id: str,
        domain: Optional[str] = None,
        subdomain: Optional[str] = None,
        project_id: Optional[str] = None,
        document_id: Optional[str] = None,
        active_tools: Optional[List[str]] = None,
        token_budget: Optional[int] = None,
        entry_ids: Optional[List[str]] = None,
        auto_apply_only: bool = False,
        entry_types: Optional[List[str]] = None,
        max_entries: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Return resolved KB entries, or an empty list on fail-open degradation."""
        ...

    async def load_auto_apply_ambient_entries(
        self,
        business_id: str,
        domain: Optional[str] = None,
        subdomain: Optional[str] = None,
        project_id: Optional[str] = None,
        document_id: Optional[str] = None,
        active_tools: Optional[List[str]] = None,
        token_budget: Optional[int] = None,
        max_entries: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Return conservative auto-apply ambient KB entries."""
        ...


@runtime_checkable
class KnowledgeBaseUsageTrackerProtocol(Protocol):
    """Tracks post-turn usage for Business Service-owned KB entries."""

    async def track_kb_usage(self, business_id: str, entry_ids: List[str]) -> None:
        """Record usage for KB entries owned by the given business."""
        ...


@runtime_checkable
class KnowledgeBaseClientProtocol(
    KnowledgeBaseContextClientProtocol, KnowledgeBaseUsageTrackerProtocol, Protocol
):
    """Full Knowledge Base client contract exposed by the Business Service adapter."""
