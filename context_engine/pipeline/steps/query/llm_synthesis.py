"""LLM synthesis step for the canonical query recipe."""

from context_engine.pipeline.phases.protocols import LLMPhaseProtocol
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.protocols import PipelineStepProtocol
from context_engine.pipeline.response_builder import internal_tool_messages


class QueryLLMSynthesisStep(PipelineStepProtocol):
    """Run the existing LLM phase with the prepared messages/context."""

    name = "llm_synthesis"

    def __init__(self, llm_phase: LLMPhaseProtocol):
        self.llm_phase = llm_phase

    def should_run(self, context: PipelineContext) -> bool:
        return context.response_bundle is None and context.pre_llm_result is not None

    async def execute(self, context: PipelineContext) -> PipelineContext:
        context.llm_result = await self.llm_phase.execute(
            context.pre_llm_result.final_messages,
            context.pre_llm_result.mcp_context,
            context.tracker,
        )
        context.pass1_response_text = context.llm_result.response_text
        context.response_mode = getattr(context.pre_llm_result.mcp_context, "response_mode", None) or "auto"
        context.evidence_messages = internal_tool_messages(context.pre_llm_result)
        context.context_strategy = getattr(context.pre_llm_result.mcp_context, "context_strategy", None)
        return context
