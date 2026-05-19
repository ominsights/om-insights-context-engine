"""Pre-LLM result construction for tool-only recipes."""

from context_engine.models.phase_results import PreLLMResult
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.protocols import PipelineStepProtocol, StepContract


class ToolResultPreLLMResultStep(PipelineStepProtocol):
    """Finalize PreLLMResult without prompt assembly for tool-only recipes."""

    name = "tool_result_pre_llm_result"
    contract = StepContract(
        name=name,
        requires=frozenset({"mcp_context", "tool_result"}),
        provides=frozenset({"pre_llm_result", "final_messages", "debug_logs"}),
    )

    def should_run(self, context: PipelineContext) -> bool:
        return (
            context.pre_llm_result is None
            and context.tool_result is not None
            and context.mcp_context is not None
        )

    async def execute(self, context: PipelineContext) -> PipelineContext:
        debug_logs = list(getattr(context.tool_result, "debug_logs", None) or [])
        context.final_messages = []
        context.debug_logs = debug_logs
        context.pre_llm_result = PreLLMResult(
            final_messages=[],
            mcp_context=context.mcp_context,
            langchain_memory=context.langchain_memory,
            session_context=context.session_context,
            debug_logs=debug_logs,
        )
        return context
