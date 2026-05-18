"""Mutable runtime context passed between in-process pipeline steps."""

from dataclasses import dataclass, field
from typing import Any, Optional

from context_engine.models.phase_results import PreLLMResult
from context_engine.models.request import Request


@dataclass
class PipelineContext:
    """Per-request state shared by composable pipeline steps."""

    request: Request
    tracker: Any
    original_query: str = ""
    context_needs: Any = None
    langchain_memory: Any = None
    session_context: Any = None
    business_resources: Any = None
    active_focus: Any = None
    mcp_context: Any = None
    tool_result: Any = None
    final_messages: Any = None
    debug_logs: list[str] = field(default_factory=list)
    pre_llm_result: Optional[PreLLMResult] = None

    def __post_init__(self) -> None:
        if not self.original_query:
            self.original_query = self.request.query
