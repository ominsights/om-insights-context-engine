"""
Query Cache Models for Pivot
============================

Models for cached Q&A pairs - the fast path.
"""

from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List

from pydantic import BaseModel, Field


class QueryCache(BaseModel):
    """
    Cached query-answer pair.
    
    Used for Tier 1 routing - if we've answered this before,
    return the cached answer (after quality gate check).
    """
    
    # Identity
    cache_id: str = Field(..., description="Unique cache entry ID")
    user_id: str = Field(..., description="User this cache belongs to")
    
    # Query
    query_text: str = Field(..., description="Original query text")
    query_embedding: List[float] = Field(
        default_factory=list,
        description="Query embedding for semantic match"
    )
    query_hash: str = Field(
        ...,
        description="SHA256 hash for exact match"
    )
    
    # Cached Response
    response_text: str = Field(..., description="Cached response")
    response_sources: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Sources used in response"
    )
    tools_used: List[str] = Field(
        default_factory=list,
        description="Tools that generated this response"
    )
    
    # Cache Metadata
    hit_count: int = Field(
        default=0,
        description="Times this cache was used"
    )
    last_hit_at: Optional[datetime] = Field(
        None,
        description="Last time cache was hit"
    )
    
    # Validity
    valid_until: datetime = Field(
        ...,
        description="Cache expiry time"
    )
    invalidated: bool = Field(
        default=False,
        description="Manually invalidated"
    )
    invalidation_reason: Optional[str] = Field(
        None,
        description="Why cache was invalidated"
    )
    
    # Timestamps
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="Cache creation timestamp"
    )
    original_query_id: str = Field(
        ...,
        description="Query that created this cache"
    )

    def to_mongo_dict(self) -> Dict[str, Any]:
        """Convert to MongoDB document format."""
        data = self.model_dump()
        data["_id"] = self.cache_id
        return data

    @classmethod
    def from_mongo_dict(cls, data: Dict[str, Any]) -> "QueryCache":
        """Create from MongoDB document."""
        if "_id" in data:
            data["cache_id"] = data.pop("_id")
        return cls(**data)
    
    def is_valid(self) -> bool:
        """Check if cache entry is still valid."""
        if self.invalidated:
            return False
        return datetime.utcnow() < self.valid_until
    
    def record_hit(self):
        """Record a cache hit."""
        self.hit_count += 1
        self.last_hit_at = datetime.utcnow()
    
    def invalidate(self, reason: str):
        """Invalidate this cache entry."""
        self.invalidated = True
        self.invalidation_reason = reason
    
    @classmethod
    def create_from_query(
        cls,
        cache_id: str,
        user_id: str,
        query_text: str,
        query_embedding: List[float],
        query_hash: str,
        response_text: str,
        response_sources: List[Dict[str, Any]],
        tools_used: List[str],
        original_query_id: str,
        ttl_hours: int = 24
    ) -> "QueryCache":
        """Create a cache entry from a query result."""
        return cls(
            cache_id=cache_id,
            user_id=user_id,
            query_text=query_text,
            query_embedding=query_embedding,
            query_hash=query_hash,
            response_text=response_text,
            response_sources=response_sources,
            tools_used=tools_used,
            valid_until=datetime.utcnow() + timedelta(hours=ttl_hours),
            original_query_id=original_query_id
        )
