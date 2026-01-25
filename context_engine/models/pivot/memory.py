"""
Memory Models for Pivot
=======================

Models for user memory - the intelligence layer.
"""

from datetime import datetime
from typing import Optional, Dict, Any, List

from pydantic import BaseModel, Field


class RecentQuery(BaseModel):
    """A recent query in immediate memory."""
    
    query_id: str = Field(..., description="Query ID")
    query_text: str = Field(..., description="Query text")
    response_summary: str = Field(..., description="Brief response summary")
    tools_used: List[str] = Field(default_factory=list, description="Tools used")
    timestamp: datetime = Field(..., description="When query was made")


class CompressedMemory(BaseModel):
    """Compressed memory for a time period."""
    
    period: str = Field(
        ...,
        description="Time period: '2025-01-20 to 2025-01-24'"
    )
    summary: str = Field(
        ...,
        description="Summary of queries in this period"
    )
    key_findings: List[str] = Field(
        default_factory=list,
        description="Key findings/facts discovered"
    )
    entities: List[str] = Field(
        default_factory=list,
        description="Named entities mentioned"
    )
    query_count: int = Field(..., description="Number of queries in period")
    compressed_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="When this was compressed"
    )


class UserPatterns(BaseModel):
    """Learned user patterns (Phase 2)."""
    
    frequent_topics: List[str] = Field(
        default_factory=list,
        description="Topics user frequently queries"
    )
    preferred_tools: List[str] = Field(
        default_factory=list,
        description="Tools user prefers"
    )
    typical_query_time: Optional[str] = Field(
        None,
        description="When user typically queries: morning, afternoon, evening"
    )
    query_style: Optional[str] = Field(
        None,
        description="User's query style: detailed, brief, technical"
    )


class UserMemory(BaseModel):
    """
    User memory entity.
    
    Three layers of memory:
    1. Recent: Last 10 queries, full detail
    2. Compressed: Past queries, summarized
    3. Patterns: Learned user patterns (Phase 2)
    """
    
    # Identity
    memory_id: str = Field(..., description="Unique memory ID (usually user_id)")
    user_id: str = Field(..., description="User this memory belongs to")
    
    # Layer 1: Recent Memory (full detail)
    recent_queries: List[RecentQuery] = Field(
        default_factory=list,
        description="Last 10 queries with full detail"
    )
    
    # Layer 2: Compressed Memory (summaries)
    compressed_memory: List[CompressedMemory] = Field(
        default_factory=list,
        description="Compressed memory by time period"
    )
    
    # Layer 3: Patterns (Phase 2)
    patterns: UserPatterns = Field(
        default_factory=UserPatterns,
        description="Learned user patterns"
    )
    
    # Timestamps
    last_query_at: Optional[datetime] = Field(
        None,
        description="When user last queried"
    )
    last_compression_at: Optional[datetime] = Field(
        None,
        description="When memory was last compressed"
    )
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="Memory creation timestamp"
    )
    updated_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="Last update timestamp"
    )

    def to_mongo_dict(self) -> Dict[str, Any]:
        """Convert to MongoDB document format."""
        data = self.model_dump()
        data["_id"] = self.memory_id
        return data

    @classmethod
    def from_mongo_dict(cls, data: Dict[str, Any]) -> "UserMemory":
        """Create from MongoDB document."""
        if "_id" in data:
            data["memory_id"] = data.pop("_id")
        return cls(**data)
    
    def add_recent_query(self, query: RecentQuery, max_recent: int = 10):
        """Add a query to recent memory, maintaining max size."""
        self.recent_queries.insert(0, query)
        if len(self.recent_queries) > max_recent:
            self.recent_queries = self.recent_queries[:max_recent]
        self.last_query_at = query.timestamp
        self.updated_at = datetime.utcnow()
    
    def needs_compression(self, threshold: int = 20) -> bool:
        """Check if memory needs compression."""
        # Compress when we have too many recent queries
        # (In practice, compression happens in POST-LLM phase)
        return len(self.recent_queries) >= threshold
    
    def get_context_for_query(self, query_text: str) -> str:
        """Get relevant context for a new query."""
        # Simple implementation - return recent queries
        # In production, this would do semantic search
        context_parts = []
        
        for q in self.recent_queries[:5]:
            context_parts.append(
                f"Previous query: {q.query_text}\n"
                f"Finding: {q.response_summary}"
            )
        
        if self.compressed_memory:
            latest = self.compressed_memory[0]
            context_parts.append(
                f"\nRecent research summary: {latest.summary}"
            )
        
        return "\n\n".join(context_parts)
