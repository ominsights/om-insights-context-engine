# context_engine/models/tool_result_envelope.py
"""
Typed Tool Result Envelope — truncation-safe wrapper for tool results.

Every tool result is normalized into this shape BEFORE prompt assembly.
SmartContextManager truncates by field priority (data first, summary/citations never),
instead of raw string slicing that can break mid-JSON.
"""

from typing import Any, List, Literal, Optional

from pydantic import BaseModel, Field


class ToolResultEnvelope(BaseModel):
    """Structured wrapper for a single tool result."""

    tool_name: str
    status: Literal["success", "error", "timeout", "empty"] = "success"
    summary: str = Field("", description="1-2 sentence summary. Never truncated.")
    data: Any = Field(None, description="Full result payload. Truncated first when over budget.")
    citations: List[str] = Field(default_factory=list, description="Source references. Never truncated.")
    confidence: Optional[float] = Field(None, description="Result confidence if available.")
    retrieval_mode: Optional[str] = Field(None, description="vector, text, hybrid, cache")
    chunk_count: Optional[int] = Field(None, description="Number of chunks retrieved.")
    truncated: bool = Field(False, description="True if data was truncated to fit context budget.")
