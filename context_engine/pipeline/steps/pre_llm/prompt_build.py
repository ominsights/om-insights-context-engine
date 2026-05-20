"""Pre-LLM prompt-building step."""

from context_engine.fusion.protocols import PromptBuilderProtocol
from context_engine.models.phase_results import PreLLMResult
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.protocols import PipelineStepProtocol, StepContract


class PromptBuildStep(PipelineStepProtocol):
    """Build final LLM messages and the PreLLM result."""

    name = "prompt_build"
    contract = StepContract(
        name=name,
        requires=frozenset(
            {"request", "tracker", "mcp_context", "tool_result", "langchain_memory"}
        ),
        provides=frozenset({"final_messages", "debug_logs", "pre_llm_result"}),
        stage_name="prompt_building",
    )

    def __init__(self, prompt_builder: PromptBuilderProtocol):
        self.prompt_builder = prompt_builder

    def should_run(self, context: PipelineContext) -> bool:
        return True

    async def execute(self, context: PipelineContext) -> PipelineContext:
        tracker = context.tracker
        tracker.start_stage("prompt_building")

        tool_result = context.tool_result
        final_messages = await self.prompt_builder.synthesize(
            context.mcp_context,
            chat_history=context.langchain_memory.chat_memory.messages,
            selection_message=tool_result.selection_message,
            tool_result_messages=tool_result.tool_result_messages,
            summary_memory=context.langchain_memory.moving_summary_buffer,
            tool_metadata_by_name=getattr(tool_result, "tool_metadata_by_name", None),
        )

        for warning in getattr(context.mcp_context, "_optimization_warnings", []):
            tracker.add_warning(
                warning.get("code", "CONTEXT_WARNING"),
                warning.get("message", ""),
                warning.get("stage", "context_optimization"),
                warning.get("severity", "info"),
            )

        tracker.end_stage(
            "prompt_building",
            metadata={"message_count": len(final_messages) if final_messages else 0},
        )

        debug_logs = tool_result.debug_logs if tool_result.debug_logs else []
        if (
            context.context_needs
            and context.context_needs.reasons
            and context.request.debug
        ):
            debug_logs.append(
                f"Context needs: {', '.join(context.context_needs.reasons)}"
            )
        if context.context_needs and getattr(
            context.context_needs, "refinement_applied", False
        ):
            debug_logs.append(
                f"Context plan refined: '{getattr(context.context_needs, 'original_query', context.original_query)}' → "
                f"'{getattr(context.context_needs, 'effective_query', context.request.query)}' "
                f"(intent={getattr(context.context_needs, 'refinement_intent', context.context_needs.query_type)}, "
                f"confidence={getattr(context.context_needs, 'refinement_confidence', 0.0) or 0.0:.2f})"
            )
        if context.active_focus and context.request.debug:
            focus_label = (
                context.active_focus.document_filename
                or context.active_focus.document_id
                or context.active_focus.project_id
                or "n/a"
            )
            debug_logs.append(
                f"Active focus: source={context.active_focus.source}, type={context.active_focus.focus_type}, "
                f"scope={focus_label}, "
                f"confidence={context.active_focus.confidence:.2f}"
            )

        context.final_messages = final_messages
        context.debug_logs = debug_logs
        context.pre_llm_result = PreLLMResult(
            final_messages=final_messages,
            mcp_context=context.mcp_context,
            langchain_memory=context.langchain_memory,
            session_context=context.session_context,
            debug_logs=debug_logs,
        )
        return context
