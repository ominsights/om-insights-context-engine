"""
Cache-specific data models for the Context Engine.
"""
from typing import Any, Dict, List, Optional
from datetime import datetime
from pydantic import BaseModel, Field, ConfigDict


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
