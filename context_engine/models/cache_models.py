"""
Cache-specific data models for the Context Engine.
"""
from typing import Any, Dict, List, Optional
from datetime import datetime
from pydantic import BaseModel, Field, ConfigDict


class CachedResponse(BaseModel):
    """Model for cached LLM responses in semantic cache."""
    model_config = ConfigDict(
        json_encoders={datetime: lambda v: v.isoformat()}
    )
    
    response: str
    timestamp: datetime
    similarity_score: float = Field(ge=0.0, le=1.0)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    session_id: str
    query_text: str


class SemanticCacheEntry(BaseModel):
    """Entry in semantic cache with embedding."""
    model_config = ConfigDict(
        json_encoders={datetime: lambda v: v.isoformat()}
    )
    
    query_embedding: List[float]
    query_text: str
    response: str
    session_id: str
    timestamp: datetime
    access_count: int = 0
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ToolCacheEntry(BaseModel):
    """Entry in MCP tool result cache."""
    model_config = ConfigDict(
        json_encoders={datetime: lambda v: v.isoformat()}
    )
    
    tool_name: str
    tool_args: Dict[str, Any]
    result: Any
    timestamp: datetime
    ttl: int
    hit_count: int = 0


class CacheStatisticsSnapshot(BaseModel):
    """Cache performance statistics snapshot."""
    model_config = ConfigDict(
        json_encoders={datetime: lambda v: v.isoformat()}
    )
    
    semantic_cache_hits: int = 0
    semantic_cache_misses: int = 0
    tool_cache_hits: int = 0
    tool_cache_misses: int = 0
    avg_similarity_score: float = 0.0
    eviction_count: int = 0
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    @property
    def semantic_hit_rate(self) -> float:
        """Calculate semantic cache hit rate."""
        total = self.semantic_cache_hits + self.semantic_cache_misses
        return self.semantic_cache_hits / total if total > 0 else 0.0
    
    @property
    def tool_hit_rate(self) -> float:
        """Calculate tool cache hit rate."""
        total = self.tool_cache_hits + self.tool_cache_misses
        return self.tool_cache_hits / total if total > 0 else 0.0


class CompressedHistory(BaseModel):
    """Result of conversation history compression."""
    summary: str
    retained_messages: List[Any]  # List of BaseMessage objects
    original_token_count: int
    compressed_token_count: int
    compression_ratio: float
    preserved_entities: List[str] = Field(default_factory=list)
    
    @property
    def token_savings(self) -> int:
        """Calculate tokens saved by compression."""
        return self.original_token_count - self.compressed_token_count


class OptimizedContext(BaseModel):
    """Optimized context fitting within token budget."""
    selected_messages: List[Any]  # List of BaseMessage objects
    selected_summaries: Optional[str] = None
    selected_tool_results: List[Any] = Field(default_factory=list)
    selected_resources: List[Any] = Field(default_factory=list)
    total_tokens: int
    ranking_scores: Dict[str, float] = Field(default_factory=dict)


class TieredCacheResult(BaseModel):
    """Result from the tiered cache system."""
    response: str
    response_mode: Optional[str] = None
    cache_tier: str = Field(description="Which tier served this: 'exact' or 'semantic'")
    similarity_score: Optional[float] = Field(None, ge=0.0, le=1.0)
    query_text: Optional[str] = None
