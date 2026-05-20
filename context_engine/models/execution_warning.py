# context_engine/models/execution_warning.py
"""
Execution Warnings — surfaces silent degradations in every CE response.

Every response includes ``execution_warnings`` so the caller knows
when something degraded without enabling debug mode.
"""

from typing import Literal

from pydantic import BaseModel, Field


class ExecutionWarning(BaseModel):
    """A single warning about degraded behavior during request processing."""

    code: str = Field(
        ..., description="Machine-readable code, e.g. TOOL_RESULT_TRUNCATED"
    )
    message: str = Field(..., description="Human-readable explanation")
    stage: str = Field(
        ..., description="Pipeline stage: cache_intercept, context_loading, etc."
    )
    severity: Literal["info", "warning", "degraded"] = "warning"


# ── Warning code constants ───────────────────────────────────────
# Use these instead of raw strings to prevent typos.

WARN_CACHE_BYPASSED = "CACHE_BYPASSED"
WARN_CACHE_WRITE_FAILED = "CACHE_WRITE_FAILED"
WARN_KB_LOAD_FAILED = "KB_LOAD_FAILED"
WARN_KB_REFINEMENT_FAILED = "KB_REFINEMENT_FAILED"
WARN_KB_REFINEMENT_TIMEOUT = "KB_REFINEMENT_TIMEOUT"
WARN_TOOL_RESULT_TRUNCATED = "TOOL_RESULT_TRUNCATED"
WARN_TOOL_EXECUTION_TIMEOUT = "TOOL_EXECUTION_TIMEOUT"
WARN_TOOL_EXECUTION_FAILED = "TOOL_EXECUTION_FAILED"
WARN_TOOL_FALLBACK_USED = "TOOL_FALLBACK_USED"
WARN_SESSION_MEMORY_DEGRADED = "SESSION_MEMORY_DEGRADED"
WARN_QUERY_REWRITE_FAILED = "QUERY_REWRITE_FAILED"
WARN_SCOPE_CONTINUITY_FAILED = "SCOPE_CONTINUITY_FAILED"
WARN_SUMMARY_TRUNCATED = "SUMMARY_TRUNCATED"
WARN_HISTORY_TRUNCATED = "HISTORY_TRUNCATED"
WARN_CONTEXT_BUDGET_EXCEEDED = "CONTEXT_BUDGET_EXCEEDED"
WARN_PIPELINE_STEP_FAILED = "PIPELINE_STEP_FAILED"
WARN_PIPELINE_STEP_TIMEOUT = "PIPELINE_STEP_TIMEOUT"
