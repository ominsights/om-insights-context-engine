"""Pre-LLM profile for structured extraction recipes."""

from typing import Optional

from context_engine.adapters.mcp_server.protocols import ToolExecutorProtocol
from context_engine.fusion.protocols import (
    ActiveFocusResolverProtocol,
    ContextNeedsDetectorProtocol,
    ContextPlanRefinerProtocol,
    MCPContextAssemblerProtocol,
    PromptBuilderProtocol,
)
from context_engine.memory.context_loading.protocols import ContextLoaderProtocol, ParallelLoaderProtocol
from context_engine.pipeline.parallel import ParallelStepGroup
from context_engine.pipeline.runner import PipelineRunner
from context_engine.pipeline.steps.pre_llm import (
    ContextNeedsStep,
    ContextPlanRefinementStep,
    CrossSessionLoadingStep,
    KnowledgeBaseLoadingStep,
    MCPContextAssemblyStep,
    PromptBuildStep,
    SessionMemoryLoadingStep,
    ToolExecutionStep,
    context_loading_metadata,
)


def build_structured_extraction_pre_llm_runner(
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
    """Build the structured-extraction Pre-LLM profile.

    Phase one preserves current extraction behavior by running the same context,
    tool, and prompt-building capabilities as the historical raw-JSON path.
    The profile is separate so extraction can later remove prompt assembly
    without touching conversational query behavior.
    """

    return PipelineRunner(
        name="structured_extraction_pre_llm",
        steps=[
            ContextNeedsStep(context_needs_detector),
            ParallelStepGroup(
                name="context_loading",
                stage_name="context_loading",
                steps=[
                    SessionMemoryLoadingStep(context_loader),
                    KnowledgeBaseLoadingStep(parallel_loader),
                    CrossSessionLoadingStep(parallel_loader),
                ],
                metadata_builder=context_loading_metadata,
            ),
            ContextPlanRefinementStep(context_plan_refiner, active_focus_resolver),
            MCPContextAssemblyStep(mcp_assembler),
            ToolExecutionStep(tool_executor),
            PromptBuildStep(prompt_builder),
        ],
    )
