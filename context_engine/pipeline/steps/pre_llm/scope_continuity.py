"""Pre-LLM scope-continuity step."""

from context_engine.fusion.protocols import ScopeContinuityResolverProtocol
from context_engine.models.execution_warning import WARN_SCOPE_CONTINUITY_FAILED
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.protocols import PipelineStepProtocol, StepContract
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine")


class ScopeContinuityStep(PipelineStepProtocol):
    """Resolve active evidence scope from validated filters and session scope history."""

    name = "scope_continuity"
    contract = StepContract(
        name=name,
        requires=frozenset({"request", "tracker", "langchain_memory", "session_context"}),
        provides=frozenset({"active_focus", "scope_decision", "scope_ledger"}),
        stage_name="scope_continuity",
    )

    def __init__(self, scope_continuity_resolver: ScopeContinuityResolverProtocol | None):
        self.scope_continuity_resolver = scope_continuity_resolver

    def should_run(self, context: PipelineContext) -> bool:
        return self.scope_continuity_resolver is not None

    async def execute(self, context: PipelineContext) -> PipelineContext:
        tracker = context.tracker
        tracker.start_stage("scope_continuity")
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
            session_meta = dict(getattr(context.session_context, "meta", None) or {})
            decision = self.scope_continuity_resolver.resolve(
                request=context.request,
                conversation_summary=conversation_summary,
                recent_messages=recent_messages,
                session_meta=session_meta,
            )
            context.scope_decision = decision
            context.scope_ledger = getattr(decision, "ledger", None)
            context.active_focus = getattr(decision, "active_focus", None)
            tracker.end_stage("scope_continuity", metadata=decision.to_trace() if hasattr(decision, "to_trace") else {})
            return context
        except Exception as exc:
            logger.warning(
                f"Scope continuity failed, continuing without inferred scope: {exc}"
            )
            tracker.end_stage("scope_continuity", metadata={"error": str(exc)})
            tracker.add_warning(
                WARN_SCOPE_CONTINUITY_FAILED,
                f"Scope continuity failed, continuing without inferred scope: {exc}",
                "scope_continuity",
                "warning",
            )
            context.scope_decision = None
            context.scope_ledger = None
            context.active_focus = None
            return context
