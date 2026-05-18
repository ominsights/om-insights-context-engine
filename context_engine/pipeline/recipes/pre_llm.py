"""Python-composed Pre-LLM pipeline recipe."""

from typing import Optional

from context_engine.integrations.mcp_server.protocols import ToolExecutorProtocol
from context_engine.fusion.protocols import (
    ActiveFocusResolverProtocol,
    ContextNeedsDetectorProtocol,
    ContextPlanRefinerProtocol,
    MCPContextAssemblerProtocol,
    PromptBuilderProtocol,
)
from context_engine.memory.context_loading.protocols import ContextLoaderProtocol, ParallelLoaderProtocol
from context_engine.pipeline.runner import PipelineRunner
from context_engine.pipeline.steps.pre_llm import (
    ContextNeedsStep,
    ContextPlanRefinementStep,
    MCPContextAssemblyStep,
    PromptBuildStep,
    SessionAndResourceLoadingStep,
    ToolExecutionStep,
)


def build_pre_llm_pipeline(
    *,
    context_loader: ContextLoaderProtocol,
    parallel_loader: ParallelLoaderProtocol,
    mcp_assembler: MCPContextAssemblerProtocol,
    tool_executor: ToolExecutorProtocol,
    prompt_builder: PromptBuilderProtocol,
    context_plan_refiner: Optional[ContextPlanRefinerProtocol],
    context_needs_detector: Optional[ContextNeedsDetectorProtocol],
    active_focus_resolver: Optional[ActiveFocusResolverProtocol],
) -> PipelineRunner:
    """Build the canonical Pre-LLM recipe in runtime order."""
    return PipelineRunner(
        name="pre_llm",
        steps=[
            ContextNeedsStep(context_needs_detector),
            SessionAndResourceLoadingStep(context_loader, parallel_loader),
            ContextPlanRefinementStep(context_plan_refiner, active_focus_resolver),
            MCPContextAssemblyStep(mcp_assembler),
            ToolExecutionStep(tool_executor),
            PromptBuildStep(prompt_builder),
        ],
    )
