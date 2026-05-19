"""LLM synthesis step for conversational query recipes."""

from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.executors.protocols import LLMExecutorProtocol
from context_engine.pipeline.protocols import PipelineStepProtocol, StepContract
from context_engine.pipeline.response_builder import internal_tool_messages


class LLMSynthesisStep(PipelineStepProtocol):
    """Run LLM synthesis with prepared messages and context."""

    name = "llm_synthesis"
    contract = StepContract(
        name=name,
        requires=frozenset({"pre_llm_result", "tracker"}),
        provides=frozenset(
            {
                "llm_result",
                "pass1_response_text",
                "response_mode",
                "evidence_messages",
                "context_strategy",
            }
        ),
        stage_name="llm_synthesis",
    )

    def __init__(self, llm_executor: LLMExecutorProtocol):
        self.llm_executor = llm_executor

    def should_run(self, context: PipelineContext) -> bool:
        return context.response_bundle is None and context.pre_llm_result is not None

    async def execute(self, context: PipelineContext) -> PipelineContext:
        context.llm_result = await self.llm_executor.execute(
            context.pre_llm_result.final_messages,
            context.pre_llm_result.mcp_context,
            context.tracker,
        )
        context.pass1_response_text = context.llm_result.response_text
        context.response_mode = (
            getattr(context.pre_llm_result.mcp_context, "response_mode", None) or "auto"
        )
        context.evidence_messages = internal_tool_messages(context.pre_llm_result)
        context.context_strategy = getattr(
            context.pre_llm_result.mcp_context, "context_strategy", None
        )
        return context
