"""Public response construction step for conversational query recipes."""

from context_engine.models.mcp_response import InternalResponseBundle
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.protocols import PipelineStepProtocol, StepContract
from context_engine.pipeline.response_builder import (
    build_public_response,
    internal_tool_messages,
    strategy_to_dict,
)
from context_engine.pipeline.executors.grounding import (
    GroundingGuardExecutor,
)


class PublicResponseStep(PipelineStepProtocol):
    """Build the final public response envelope from completed query state."""

    name = "public_response"
    contract = StepContract(
        name=name,
        requires=frozenset({"request", "llm_result", "pre_llm_result", "tracker"}),
        provides=frozenset({"response_bundle"}),
    )

    def should_run(self, context: PipelineContext) -> bool:
        return context.response_bundle is None and context.llm_result is not None

    async def execute(self, context: PipelineContext) -> PipelineContext:
        tool_messages = internal_tool_messages(context.pre_llm_result)
        public = build_public_response(
            request=context.request,
            tracker=context.tracker,
            response_text=context.llm_result.response_text,
            response_mode=context.response_mode,
            context_strategy=strategy_to_dict(
                getattr(context.pre_llm_result.mcp_context, "context_strategy", None)
            ),
            debug_logs=context.pre_llm_result.debug_logs
            if context.request.debug
            else [],
            tool_results=tool_messages,
            combined_token_usage=context.llm_result.token_usage,
            preferred_tools=(
                getattr(context.pre_llm_result.mcp_context, "_tool_stage_summary", {})
                or {}
            ).get("executed_tools", []),
        )
        context.response_bundle = InternalResponseBundle(
            public=public,
            tool_messages=tool_messages,
            grounding_guard_result=GroundingGuardExecutor.result_to_dict(
                context.grounding_result
            ),
        )
        return context
