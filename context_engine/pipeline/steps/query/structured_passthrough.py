"""Structured-extraction passthrough step for raw JSON response requests."""

from context_engine.models.mcp_response import InternalResponseBundle
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.protocols import PipelineStepProtocol
from context_engine.pipeline.recipes.structured_extraction.response_builder import (
    build_structured_passthrough_response,
    is_raw_structured_extraction,
)
from context_engine.pipeline.response_builder import internal_tool_messages


class QueryStructuredPassthroughStep(PipelineStepProtocol):
    """Return raw structured tool output without running LLM synthesis."""

    name = "structured_passthrough"

    def should_run(self, context: PipelineContext) -> bool:
        return (
            context.response_bundle is None
            and context.pre_llm_result is not None
            and is_raw_structured_extraction(context.request)
        )

    async def execute(self, context: PipelineContext) -> PipelineContext:
        tool_messages = internal_tool_messages(context.pre_llm_result)
        public = build_structured_passthrough_response(
            request=context.request,
            tracker=context.tracker,
            pre_llm_result=context.pre_llm_result,
            tool_messages=tool_messages,
        )
        context.tracker.complete(
            response=public.response,
            status="success",
            metadata={"response_mode": public.response_mode, "structured_passthrough": True},
        )
        context.response_bundle = InternalResponseBundle(
            public=public,
            tool_messages=tool_messages,
            grounding_guard_result=None,
        )
        return context
