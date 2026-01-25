"""
Query Models for Pivot
======================

Models for query history and results.
"""

from datetime import datetime
from enum import Enum
from typing import Optional, Dict, Any, List

from pydantic import BaseModel, Field


class QueryRoute(str, Enum):
    """How the query was routed."""
    CACHE_HIT = "cache_hit"          # Served from query cache
    MEMORY_HIT = "memory_hit"        # Synthesized from memory (Phase 2)
    FULL_PIPELINE = "full_pipeline"  # Full PRE-LLM/LLM/POST-LLM


class QuerySource(BaseModel):
    """A source used in the response."""
    
    type: str = Field(
        ...,
        description="Source type: document, precedent, statute, etc."
    )
    document_id: Optional[str] = Field(None, description="Document ID if from user docs")
    filename: Optional[str] = Field(None, description="Document filename")
    snippet: str = Field(..., description="Relevant snippet")
    relevance_score: float = Field(..., description="Relevance score 0-1")
    page_number: Optional[int] = Field(None, description="Page number if applicable")
    
    # For external sources
    case_name: Optional[str] = Field(None, description="Case name for precedents")
    citation: Optional[str] = Field(None, description="Legal citation")
    url: Optional[str] = Field(None, description="External URL")


class QueryFeedback(BaseModel):
    """User feedback on a query response."""
    
    rating: Optional[str] = Field(
        None,
        description="Rating: positive, negative, null"
    )
    comment: Optional[str] = Field(
        None,
        description="User comment"
    )
    submitted_at: Optional[datetime] = Field(
        None,
        description="When feedback was submitted"
    )


class Query(BaseModel):
    """
    Query history entry.
    
    Stores every query and its response for:
    - User history
    - Analytics
    - Memory building
    - Cache population
    """
    
    # Identity
    query_id: str = Field(..., description="Unique query ID")
    user_id: str = Field(..., description="User who made the query")
    session_id: str = Field(..., description="Session context")
    
    # Query
    query_text: str = Field(..., description="User's query text")
    query_embedding: List[float] = Field(
        default_factory=list,
        description="Query embedding for semantic search"
    )
    
    # Tools
    tools_selected: List[str] = Field(
        default_factory=list,
        description="Tools used for this query"
    )
    tools_auto_selected: bool = Field(
        default=False,
        description="Whether tools were auto-selected by system"
    )
    
    # Response
    response_text: str = Field(..., description="Generated response")
    response_sources: List[QuerySource] = Field(
        default_factory=list,
        description="Sources used in response"
    )
    
    # Routing (NEW for pivot)
    route: QueryRoute = Field(
        default=QueryRoute.FULL_PIPELINE,
        description="How query was routed"
    )
    cache_similarity: Optional[float] = Field(
        None,
        description="Similarity score if cache was checked"
    )
    quality_gate_score: Optional[float] = Field(
        None,
        description="Quality gate score if cache hit"
    )
    
    # Feedback
    feedback: QueryFeedback = Field(
        default_factory=QueryFeedback,
        description="User feedback"
    )
    
    # Performance
    latency_ms: int = Field(..., description="Total query latency")
    tokens_used: int = Field(default=0, description="LLM tokens used")
    cost_usd: float = Field(default=0.0, description="Estimated cost")
    
    # Timestamps
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="Query timestamp"
    )

    def to_mongo_dict(self) -> Dict[str, Any]:
        """Convert to MongoDB document format."""
        data = self.model_dump()
        data["_id"] = self.query_id
        # Convert enum to string
        data["route"] = self.route.value
        # Convert sources to dicts
        data["response_sources"] = [s.model_dump() for s in self.response_sources]
        data["feedback"] = self.feedback.model_dump()
        return data

    @classmethod
    def from_mongo_dict(cls, data: Dict[str, Any]) -> "Query":
        """Create from MongoDB document."""
        if "_id" in data:
            data["query_id"] = data.pop("_id")
        # Convert route string to enum
        if "route" in data and isinstance(data["route"], str):
            data["route"] = QueryRoute(data["route"])
        return cls(**data)
    
    def was_helpful(self) -> Optional[bool]:
        """Check if user found this helpful."""
        if self.feedback.rating == "positive":
            return True
        elif self.feedback.rating == "negative":
            return False
        return None
