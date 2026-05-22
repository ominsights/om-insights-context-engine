# context_engine/models/execution_policy.py
"""
Execution Policy — governs CE behavior for a single request.

Parsed from request.metadata.execution_policy. When absent, defaults
produce identical behavior to pre-policy CE (backward compatible).

This is the governance surface for:
- Frontend (skip_cache, must_cite)
- Runtime model/tool governance (llm_tier, allowed_tools, max_tool_calls)
- Enterprise compliance (blocked_tools, max_response_tokens)
"""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class ExecutionPolicy(BaseModel):
    """Typed governance object for a single CE request."""

    # ── Tool governance ──────────────────────────────────────────
    allowed_tools: Optional[List[str]] = Field(
        None, description="Tool whitelist. None = all allowed.")
    blocked_tools: Optional[List[str]] = Field(
        None, description="Tool blacklist. Takes precedence over allowed_tools.")
    max_tool_calls: int = Field(
        3, ge=1, le=10, description="Cap on tool invocations after LLM selection.")
    tool_stage_deadline_seconds: Optional[float] = Field(
        None,
        description=(
            "Optional per-request MCP tool-stage deadline. Use only for async "
            "workflows that are not constrained by the browser-visible query SLA."
        ),
    )
    tool_execution_timeout_seconds: Optional[float] = Field(
        None,
        ge=1,
        le=120,
        description=(
            "Optional per-tool MCP execution timeout for async workflows. "
            "Browser-visible query paths should rely on service defaults."
        ),
    )
    require_tool: bool = Field(
        True, description="False = allow pure-LLM response with no tool calls. "
                          "Seed field — selector prompt always requests tools. "
                          "Wire to selector prompt override when needed.")

    # ── Output governance ────────────────────────────────────────
    must_cite: bool = Field(
        True, description="Require source citations in LLM responses. Default: True — "
                          "professionals need to verify sources.")
    max_response_tokens: Optional[int] = Field(
        None, ge=100, le=16000, description="Override default LLM max_tokens.")

    # ── Cache governance ─────────────────────────────────────────
    skip_cache: bool = Field(
        False, description="Bypass tiered cache entirely for this request.")
    cache_write: bool = Field(
        True, description="Allow writing result to cache. False = read-only.")

    # ── Model governance ────────────────────────────────────────
    llm_tier: Optional[Literal["fast", "standard", "strong"]] = Field(
        None,
        description="Model tier hint routed by DefaultModelSelector for synthesis.",
    )

    @classmethod
    def from_metadata(cls, metadata: dict) -> "ExecutionPolicy":
        """
        Parse from request.metadata safely.

        Returns default policy on any parse error (never fails the request).
        """
        raw = metadata.get("execution_policy") if metadata else None
        if not raw or not isinstance(raw, dict):
            return cls()
        try:
            return cls(**raw)
        except Exception:
            return cls()
