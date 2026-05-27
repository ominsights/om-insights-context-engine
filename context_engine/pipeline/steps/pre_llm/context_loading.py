"""Pre-LLM context loading step."""

from typing import Any

from langchain_classic.memory import ConversationSummaryBufferMemory
from langchain_core.chat_history import InMemoryChatMessageHistory

from context_engine.memory.context_loading.models import ParallelLoadResult
from context_engine.memory.context_loading.protocols import (
    ContextLoaderProtocol,
    ParallelLoaderProtocol,
)
from context_engine.memory.session_memory.langchain_history_adapter import (
    LCMessageHistoryAdapter,
)
from context_engine.models.execution_warning import (
    WARN_KB_LOAD_FAILED,
    WARN_SESSION_MEMORY_DEGRADED,
)
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.protocols import PipelineStepProtocol, StepContract
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine")


def _ensure_business_resources(context: PipelineContext) -> ParallelLoadResult:
    """Keep the legacy aggregate resource shape available for downstream assembly."""
    if not isinstance(context.business_resources, ParallelLoadResult):
        context.business_resources = ParallelLoadResult(
            cross_session_memory=context.cross_session_context or {},
            kb_entries=list(context.kb_entries or []),
            load_times=dict(context.context_load_times or {}),
            errors=list(context.context_load_errors or []),
        )
    return context.business_resources


def _merge_parallel_result(
    context: PipelineContext, result: ParallelLoadResult
) -> None:
    """Merge one resource-load result into direct fields and compatibility aggregate."""
    if result.kb_entries:
        context.kb_entries = list(result.kb_entries)
    if result.cross_session_memory:
        context.cross_session_context = dict(result.cross_session_memory)
    context.context_load_times.update(result.load_times or {})
    context.context_load_errors.extend(result.errors or [])

    resources = _ensure_business_resources(context)
    resources.kb_entries = list(context.kb_entries or [])
    resources.cross_session_memory = dict(context.cross_session_context or {})
    resources.load_times = dict(context.context_load_times or {})
    resources.errors = list(context.context_load_errors or [])


def context_loading_metadata(context: PipelineContext) -> dict[str, Any]:
    """Build the same context-loading trace metadata after split parallel loaders finish."""
    memory = context.langchain_memory
    summary = getattr(memory, "moving_summary_buffer", "") if memory else ""
    messages = (
        getattr(getattr(memory, "chat_memory", None), "messages", []) if memory else []
    )
    context_needs = context.context_needs
    return {
        "has_prior_context": context.session_context is not None,
        "summary_length": len(summary) if summary else 0,
        "history_message_count": len(messages or []),
        "load_errors": list(context.context_load_errors or []),
        "load_times": dict(context.context_load_times or {}),
        "context_needs": context_needs.model_dump()
        if hasattr(context_needs, "model_dump")
        else None,
    }


class SessionMemoryLoadingStep(PipelineStepProtocol):
    """Load current-session memory from Redis/MongoDB with safe fallback."""

    name = "session_memory_loading"
    contract = StepContract(
        name=name,
        requires=frozenset({"request", "tracker"}),
        provides=frozenset({"langchain_memory", "session_context"}),
        stage_name="context_loading",
    )

    def __init__(self, context_loader: ContextLoaderProtocol):
        self.context_loader = context_loader

    def should_run(self, context: PipelineContext) -> bool:
        return True

    async def execute(self, context: PipelineContext) -> PipelineContext:
        tracker = context.tracker
        request = context.request
        data_type = getattr(request, "data_type", "general")

        try:
            (
                context.langchain_memory,
                context.session_context,
            ) = await self.context_loader.load_session_context(
                business_id=request.business_id,
                session_id=request.session_id,
                user_id=request.user_id,
                data_type=data_type,
            )
        except Exception as session_result:
            logger.error(
                f"Failed to load session memory: {session_result}",
                extra={
                    "business_id": request.business_id,
                    "session_id": request.session_id,
                },
            )
            context.langchain_memory = await self._create_fallback_memory(request)
            context.session_context = None
            tracker.add_warning(
                WARN_SESSION_MEMORY_DEGRADED,
                f"Session memory load failed, using fallback: {session_result}",
                "context_loading",
                "degraded",
            )
        return context

    async def _create_fallback_memory(self, request: Any) -> Any:
        """Create fallback memory when session loading fails."""
        if not request.session_id:
            return ConversationSummaryBufferMemory(
                llm=self.context_loader.language_model,
                chat_memory=InMemoryChatMessageHistory(),
                return_messages=True,
                max_token_limit=1600,
            )

        history_adapter = LCMessageHistoryAdapter(
            store=self.context_loader.store,
            business_id=request.business_id,
            session_id=request.session_id,
            user_id=request.user_id,
        )
        return ConversationSummaryBufferMemory(
            llm=self.context_loader.language_model,
            chat_memory=history_adapter,
            return_messages=True,
            max_token_limit=1600,
        )


class KnowledgeBaseLoadingStep(PipelineStepProtocol):
    """Load Business Service Knowledge Base entries when selected or safely auto-applied."""

    name = "knowledge_base_loading"
    contract = StepContract(
        name=name,
        requires=frozenset({"request", "tracker", "context_needs"}),
        provides=frozenset(
            {"business_resources", "kb_entries", "context_load_metadata"}
        ),
        stage_name="context_loading",
    )

    def __init__(self, parallel_loader: ParallelLoaderProtocol):
        self.parallel_loader = parallel_loader

    def should_run(self, context: PipelineContext) -> bool:
        metadata = getattr(context.request, "metadata", {}) or {}
        return bool(metadata.get("kb_entry_ids")) or bool(
            getattr(context.context_needs, "candidate_kb_needed", False)
        ) or bool(metadata.get("record_scope"))

    async def execute(self, context: PipelineContext) -> PipelineContext:
        try:
            result = await self.parallel_loader.load_kb_context(
                request=context.request,
                context_needs=context.context_needs,
            )
        except Exception as exc:
            logger.error(
                f"Failed to load KB context: {exc}",
                extra={"business_id": context.request.business_id, "error": str(exc)},
            )
            result = ParallelLoadResult(errors=[str(exc)])

        _merge_parallel_result(context, result)
        for err in result.errors or []:
            context.tracker.add_warning(
                WARN_KB_LOAD_FAILED, str(err), "context_loading", "warning"
            )
        return context


class CrossSessionLoadingStep(PipelineStepProtocol):
    """Load other-session summaries only when the deterministic plan requests them."""

    name = "cross_session_loading"
    contract = StepContract(
        name=name,
        requires=frozenset({"request", "tracker", "context_needs"}),
        provides=frozenset(
            {"business_resources", "cross_session_context", "context_load_metadata"}
        ),
        stage_name="context_loading",
    )

    def __init__(self, parallel_loader: ParallelLoaderProtocol):
        self.parallel_loader = parallel_loader

    def should_run(self, context: PipelineContext) -> bool:
        return bool(getattr(context.context_needs, "needs_cross_session", False))

    async def execute(self, context: PipelineContext) -> PipelineContext:
        try:
            result = await self.parallel_loader.load_cross_session_context(
                request=context.request,
                context_needs=context.context_needs,
            )
        except Exception as exc:
            logger.error(
                f"Failed to load cross-session context: {exc}",
                extra={"business_id": context.request.business_id, "error": str(exc)},
            )
            result = ParallelLoadResult(errors=[str(exc)])

        _merge_parallel_result(context, result)
        return context
