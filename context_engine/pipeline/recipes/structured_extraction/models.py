"""Models for the structured extraction endpoint."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class StructuredExtractionRequest(BaseModel):
    """Generic structured extraction request payload.

    Business Service assembles the full prompt and passes it as `query`.
    Context Engine treats it as an opaque instruction string.
    """

    business_id: str = Field(min_length=3, max_length=100)
    user_id: str | None = Field(default=None, max_length=100)
    domain: str = Field(
        default="all",
        max_length=50,
        description="Metadata-only domain tag; not a code branch.",
    )
    tier: Literal["free", "pro", "enterprise"] = "free"
    document_ids: list[str] | None = Field(default=None, max_length=50)
    project_id: str | None = Field(default=None, max_length=120)
    query: str = Field(
        min_length=1, description="Full prompt assembled by the calling service."
    )
    response_mode: Literal["auto", "summary", "tabular", "detailed", "raw_json"] = (
        "raw_json"
    )
    token_budget: int = Field(default=4000, ge=-1, le=128000)
    active_tools: list[str] = Field(default_factory=list, max_length=10)
    request_id: str | None = Field(default=None, max_length=100)
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Opaque tracing/context metadata."
    )
