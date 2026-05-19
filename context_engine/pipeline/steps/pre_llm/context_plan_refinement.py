"""Pre-LLM active-focus resolution and context-plan refinement step."""

from typing import Any

from context_engine.fusion.protocols import (
    ActiveFocusResolverProtocol,
    ContextPlanRefinerProtocol,
)
from context_engine.models.execution_warning import WARN_QUERY_REWRITE_FAILED
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.protocols import PipelineStepProtocol, StepContract
from context_engine.scope import trusted_document_filenames
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine")


class ContextPlanRefinementStep(PipelineStepProtocol):
    """Resolve active focus and optionally refine the deterministic plan."""

    name = "context_plan_refinement"
    contract = StepContract(
        name=name,
        requires=frozenset({"request", "tracker", "context_needs", "langchain_memory"}),
        provides=frozenset({"active_focus", "context_needs", "request"}),
        stage_name="context_plan_refinement",
    )

    def __init__(
        self,
        context_plan_refiner: ContextPlanRefinerProtocol | None,
        active_focus_resolver: ActiveFocusResolverProtocol | None,
    ):
        self.context_plan_refiner = context_plan_refiner
        self.active_focus_resolver = active_focus_resolver

    def should_run(self, context: PipelineContext) -> bool:
        return True

    async def execute(self, context: PipelineContext) -> PipelineContext:
        context.active_focus = self._resolve_active_focus(context)

        has_explicit_tools = bool(getattr(context.request, "active_tools", None))
        if has_explicit_tools:
            return context

        context.context_needs = await self._refine_context_plan(context)
        effective_query = (
            getattr(context.context_needs, "effective_query", None)
            if context.context_needs
            else None
        )
        if (
            getattr(context.context_needs, "refinement_applied", False)
            and effective_query
        ):
            context.request = context.request.model_copy(
                update={"query": effective_query}
            )
        return context

    def _resolve_active_focus(self, context: PipelineContext) -> Any:
        """Resolve working-memory focus from already-loaded request/session context."""
        if not self.active_focus_resolver:
            return None

        tracker = context.tracker
        tracker.start_stage("active_focus_resolution")
        try:
            recent_messages = list(
                getattr(
                    getattr(context.langchain_memory, "chat_memory", None),
                    "messages",
                    [],
                )
                or []
            )
            conversation_summary = (
                getattr(context.langchain_memory, "moving_summary_buffer", "") or ""
            )
            active_focus = self.active_focus_resolver.resolve(
                request=context.request,
                conversation_summary=conversation_summary,
                recent_messages=recent_messages,
            )
            tracker.end_stage(
                "active_focus_resolution",
                metadata=active_focus.model_dump()
                if active_focus
                else {"resolved": False},
            )
            return active_focus
        except Exception as e:
            logger.warning(
                f"Active focus resolution failed, continuing without focus: {e}"
            )
            tracker.end_stage("active_focus_resolution", metadata={"error": str(e)})
            return None

    async def _refine_context_plan(self, context: PipelineContext) -> Any:
        """
        Optionally refine ContextPlan after session memory is available.

        Deterministic pre-load signals remain authoritative for context loading;
        refinement only shapes downstream query interpretation, layout hints, and
        trace metadata.
        """
        context_needs = context.context_needs
        if not self.context_plan_refiner or not context_needs:
            return context_needs
        if not getattr(context_needs, "should_refine_with_llm", False):
            return context_needs

        tracker = context.tracker
        tracker.start_stage("context_plan_refinement")
        try:
            refined_plan = await self.context_plan_refiner.refine(
                request=context.request,
                plan=context_needs,
                conversation_summary=context.langchain_memory.moving_summary_buffer
                or "",
                recent_messages=context.langchain_memory.chat_memory.messages or [],
                document_filenames=trusted_document_filenames(context.request),
                active_focus=context.active_focus,
            )
            tracker.end_stage(
                "context_plan_refinement",
                metadata={
                    "applied": getattr(refined_plan, "refinement_applied", False),
                    "confidence": getattr(refined_plan, "refinement_confidence", None),
                    "intent": getattr(refined_plan, "refinement_intent", None),
                    "rejected_reason": getattr(
                        refined_plan, "refinement_rejected_reason", None
                    ),
                    "focus_source": getattr(context.active_focus, "source", None)
                    if context.active_focus
                    else None,
                },
            )
            return refined_plan

        except Exception as e:
            logger.warning(
                f"Context plan refinement failed, continuing with deterministic plan: {e}"
            )
            tracker.end_stage("context_plan_refinement", metadata={"error": str(e)})
            tracker.add_warning(
                WARN_QUERY_REWRITE_FAILED,
                f"Context plan refinement failed, using deterministic plan: {e}",
                "context_plan_refinement",
            )
            return context_needs
