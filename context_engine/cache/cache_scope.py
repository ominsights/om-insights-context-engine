# context_engine/cache/cache_scope.py
"""
Cache Scope — deterministic scope key from request attributes.

Ensures cached responses are only returned when the request context matches:
- Same business
- Same domain
- Same tool selection (or both auto-selected)
- Same document context

Without this, a query answered using document_search could be returned
for the same query answered using general_knowledge — wrong answer.
"""

import hashlib
from dataclasses import dataclass
from typing import List, Optional

from context_engine.models.request import Request


@dataclass(frozen=True)
class CacheScope:
    """
    Immutable scope key for cache isolation.

    Two requests produce the same scope only when they share
    business, domain, tool selection, and document context.
    """

    business_id: str
    domain: str
    tool_signature: str
    doc_signature: str

    @classmethod
    def from_request(cls, request: Request) -> "CacheScope":
        """
        Build scope from a Context Engine request.

        Args:
            request: Incoming Context Engine request

        Returns:
            Frozen CacheScope instance
        """
        tool_sig = cls._hash_list(sorted(request.active_tools)) if request.active_tools else "auto"
        doc_sig = cls._hash_list(sorted(request.document_filenames)) if request.document_filenames else "none"

        return cls(
            business_id=request.business_id,
            domain=request.domain or "all",
            tool_signature=tool_sig,
            doc_signature=doc_sig,
        )

    @property
    def scope_key(self) -> str:
        """Deterministic string for cache key construction."""
        return f"{self.business_id}:{self.domain}:{self.tool_signature}:{self.doc_signature}"

    @property
    def tag_safe_scope_key(self) -> str:
        """
        Scope key safe for Redis Search TAG fields.

        Uses double-underscore delimiter to avoid collision with single
        underscores in business IDs (e.g., kumar_law_firm).
        """
        return f"{self.business_id}__{self.domain}__{self.tool_signature}__{self.doc_signature}"

    @staticmethod
    def _hash_list(items: List[str]) -> str:
        """MD5 hash of pipe-joined sorted list, truncated to 8 chars."""
        joined = "|".join(items)
        return hashlib.md5(joined.encode()).hexdigest()[:8]
