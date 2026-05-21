"""Pre-LLM profile for structured extraction recipes."""

from typing import Optional

from context_engine.adapters.mcp_server.protocols import ToolExecutorProtocol
from context_engine.fusion.protocols import (
    ContextNeedsDetectorProtocol,
    MCPContextAssemblerProtocol,
)
from context_engine.pipeline.runner import PipelineRunner
from context_engine.pipeline.steps.pre_llm import (
    ContextNeedsStep,
    MCPContextAssemblyStep,
    ScopeValidationStep,
    ToolResultPreLLMResultStep,
    ToolExecutionStep,
)


def build_structured_extraction_pre_llm_runner(
    *,
    mcp_assembler: MCPContextAssemblerProtocol,
    tool_executor: ToolExecutorProtocol,
    context_needs_detector: Optional[ContextNeedsDetectorProtocol],
    scope_validator: object | None = None,
    scope_validation_enabled: bool = True,
) -> PipelineRunner:
    """Build the lean structured-extraction Pre-LLM profile."""

    return PipelineRunner(
        name="structured_extraction_pre_llm",
        steps=[
            ContextNeedsStep(context_needs_detector),
            ScopeValidationStep(scope_validator, enabled=scope_validation_enabled),
            MCPContextAssemblyStep(mcp_assembler),
            ToolExecutionStep(tool_executor),
            ToolResultPreLLMResultStep(),
        ],
    )
