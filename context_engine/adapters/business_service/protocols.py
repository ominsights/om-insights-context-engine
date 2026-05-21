"""Business Service capability contracts.

Used by: context loading, scope validation, post-turn hooks, and PostLLM executors.
Implemented by: BusinessServiceKnowledgeBaseClient, BusinessServiceDocumentScopeClient,
and BusinessServiceLearningObservationClient.
Wired in: ContextLoadingContainer, route recipe containers, and ContextEngineContainer.
"""

from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

__all__ = [
    "DocumentScopeValidationClientProtocol",
    "KnowledgeBaseClientProtocol",
    "KnowledgeBaseContextClientProtocol",
    "KnowledgeBaseUsageTrackerProtocol",
    "LearningObservationClientProtocol",
]


@runtime_checkable
class DocumentScopeValidationClientProtocol(Protocol):
    """Validates CE/MCP document scope through the Business Service owner."""

    async def validate_document_scope(
        self,
        *,
        business_id: str,
        document_ids: list[str],
        project_id: str | None = None,
    ) -> Dict[str, Any]:
        """Return the business-owned subset of the requested document/project scope."""
        ...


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


@runtime_checkable
class LearningObservationClientProtocol(Protocol):
    """Records observe-only CE learning candidates through Business Service."""

    async def record_learning_observations(
        self,
        *,
        business_id: str,
        payload: Dict[str, Any],
        timeout: float | None = None,
    ) -> None:
        """Persist learning observations best-effort. Implementations must fail open."""
        ...
