"""Pre-LLM profile for the conversational query recipe."""

from typing import Optional

from context_engine.adapters.mcp_server.protocols import ToolExecutorProtocol
from context_engine.fusion.protocols import (
    ContextNeedsDetectorProtocol,
    ContextPlanRefinerProtocol,
    MCPContextAssemblerProtocol,
    PromptBuilderProtocol,
    ScopeContinuityResolverProtocol,
)
from context_engine.memory.context_loading.protocols import (
    ContextLoaderProtocol,
    ParallelLoaderProtocol,
)
from context_engine.pipeline.parallel import ParallelStepGroup
from context_engine.pipeline.runner import PipelineRunner
from context_engine.pipeline.steps.pre_llm import (
    ContextNeedsStep,
    ContextPlanRefinementStep,
    CrossSessionLoadingStep,
    KnowledgeBaseLoadingStep,
    MCPContextAssemblyStep,
    PromptBuildStep,
    RecordContextMemoryStep,
    ScopeValidationApplyStep,
    ScopeContinuityStep,
    ScopeValidationStep,
    SessionMemoryLoadingStep,
    ToolExecutionStep,
    context_loading_metadata,
)


def build_conversational_query_pre_llm_runner(
    *,
    context_loader: ContextLoaderProtocol,
    parallel_loader: ParallelLoaderProtocol,
    mcp_assembler: MCPContextAssemblerProtocol,
    tool_executor: ToolExecutorProtocol,
    prompt_builder: PromptBuilderProtocol,
    context_plan_refiner: Optional[ContextPlanRefinerProtocol],
    context_needs_detector: Optional[ContextNeedsDetectorProtocol],
    scope_continuity_resolver: Optional[ScopeContinuityResolverProtocol],
    record_context_memory_store: object | None = None,
    scope_validator: object | None = None,
    scope_validation_enabled: bool = True,
    record_context_memory_enabled: bool = True,
    record_context_memory_max_payload_chars: int = 60000,
) -> PipelineRunner:
    """Build the canonical conversational-query Pre-LLM profile."""

    return PipelineRunner(
        name="conversational_query_pre_llm",
        steps=[
            ContextNeedsStep(context_needs_detector),
            ParallelStepGroup(
                name="context_loading",
                stage_name="context_loading",
                steps=[
                    SessionMemoryLoadingStep(context_loader),
                    KnowledgeBaseLoadingStep(parallel_loader),
                    CrossSessionLoadingStep(parallel_loader),
                    ScopeValidationStep(
                        scope_validator,
                        enabled=scope_validation_enabled,
                        apply_filters=False,
                    ),
                ],
                metadata_builder=context_loading_metadata,
            ),
            ScopeValidationApplyStep(enabled=scope_validation_enabled),
            RecordContextMemoryStep(
                record_context_memory_store,
                enabled=record_context_memory_enabled,
                max_payload_chars=record_context_memory_max_payload_chars,
            ),
            ScopeContinuityStep(scope_continuity_resolver),
            ContextPlanRefinementStep(context_plan_refiner),
            MCPContextAssemblyStep(mcp_assembler),
            ToolExecutionStep(tool_executor),
            PromptBuildStep(prompt_builder),
        ],
    )
