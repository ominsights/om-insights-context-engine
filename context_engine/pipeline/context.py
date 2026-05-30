"""Mutable runtime context passed between in-process pipeline steps."""

from dataclasses import dataclass, field
from typing import Any, Optional

from context_engine.models.mcp_response import InternalResponseBundle
from context_engine.models.phase_results import PreLLMResult
from context_engine.models.request import Request


@dataclass
class PipelineContext:
    """Per-request state shared by composable pipeline steps."""

    request: Request
    tracker: Any
    recipe_name: str = ""
    original_query: str = ""
    context_needs: Any = None
    langchain_memory: Any = None
    session_context: Any = None
    kb_entries: list[dict[str, Any]] = field(default_factory=list)
    cross_session_context: dict[str, Any] = field(default_factory=dict)
    context_load_times: dict[str, float] = field(default_factory=dict)
    context_load_errors: list[str] = field(default_factory=list)
    business_resources: Any = None
    active_focus: Any = None
    scope_decision: Any = None
    scope_ledger: Any = None
    mcp_context: Any = None
    tool_result: Any = None
    final_messages: Any = None
    debug_logs: list[str] = field(default_factory=list)
    pre_llm_result: Optional[PreLLMResult] = None
    llm_result: Any = None
    pass1_response_text: Optional[str] = None
    response_mode: str = "auto"
    evidence_messages: list[Any] = field(default_factory=list)
    scope_validation: dict[str, Any] = field(default_factory=dict)
    record_context_memory: dict[str, Any] = field(default_factory=dict)
    cache_tier: Optional[str] = None
    tracker_completion_metadata: dict[str, Any] = field(default_factory=dict)
    context_strategy: Any = None
    kb_refinement_triggered: bool = False
    grounding_result: Any = None
    response_bundle: Optional[InternalResponseBundle] = None

    def __post_init__(self) -> None:
        if not self.original_query:
            self.original_query = self.request.query
