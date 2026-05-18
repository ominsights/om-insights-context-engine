"""Pre-LLM phase execution step for the canonical query recipe."""

from context_engine.pipeline.phases.protocols import PreLLMPhaseProtocol
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.protocols import PipelineStepProtocol


class QueryPreLLMStep(PipelineStepProtocol):
    """Run the existing Pre-LLM phase adapter and store its result."""

    name = "query_pre_llm"

    def __init__(self, pre_llm_phase: PreLLMPhaseProtocol):
        self.pre_llm_phase = pre_llm_phase

    def should_run(self, context: PipelineContext) -> bool:
        return context.response_bundle is None

    async def execute(self, context: PipelineContext) -> PipelineContext:
        pre_llm_result = await self.pre_llm_phase.execute(context.request, context.tracker)
        context.pre_llm_result = pre_llm_result
        context.mcp_context = pre_llm_result.mcp_context
        context.final_messages = pre_llm_result.final_messages
        context.debug_logs = pre_llm_result.debug_logs
        return context
