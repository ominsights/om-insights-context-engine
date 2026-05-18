# context_engine/pipeline/phases/pre_llm/default_pre_llm_phase.py
"""Default Pre-LLM phase as a Python-composed pipeline recipe."""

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
from context_engine.models.phase_results import PreLLMResult
from context_engine.models.request import Request
from context_engine.pipeline.phases.protocols import PreLLMPhaseProtocol
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.recipes.pre_llm import build_pre_llm_pipeline


class DefaultPreLLMPhase(PreLLMPhaseProtocol):
    """Compose the pre-LLM capability steps in the canonical order."""

    def __init__(
        self,
        context_loader: ContextLoaderProtocol,
        parallel_loader: ParallelLoaderProtocol,
        mcp_assembler: MCPContextAssemblerProtocol,
        tool_executor: ToolExecutorProtocol,
        prompt_builder: PromptBuilderProtocol,
        context_plan_refiner: Optional[ContextPlanRefinerProtocol] = None,
        context_needs_detector: Optional[ContextNeedsDetectorProtocol] = None,
        active_focus_resolver: Optional[ActiveFocusResolverProtocol] = None,
    ):
        self.context_loader = context_loader
        self.parallel_loader = parallel_loader
        self.mcp_assembler = mcp_assembler
        self.tool_executor = tool_executor
        self.prompt_builder = prompt_builder
        self.context_plan_refiner = context_plan_refiner
        self.context_needs_detector = context_needs_detector
        self.active_focus_resolver = active_focus_resolver
        self._runner = build_pre_llm_pipeline(
            context_loader=context_loader,
            parallel_loader=parallel_loader,
            mcp_assembler=mcp_assembler,
            tool_executor=tool_executor,
            prompt_builder=prompt_builder,
            context_plan_refiner=context_plan_refiner,
            context_needs_detector=context_needs_detector,
            active_focus_resolver=active_focus_resolver,
        )

    async def execute(self, request: Request, tracker) -> PreLLMResult:
        """Execute the pre-LLM recipe and return the existing phase result."""
        context = await self._runner.run(PipelineContext(request=request, tracker=tracker))
        return context.pre_llm_result
