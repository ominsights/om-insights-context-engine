"""Pre-LLM context loading step."""

import asyncio
from typing import Any

from langchain_classic.memory import ConversationSummaryBufferMemory
from langchain_core.chat_history import InMemoryChatMessageHistory

from context_engine.memory.context_loading.models import ParallelLoadResult
from context_engine.memory.context_loading.protocols import ContextLoaderProtocol, ParallelLoaderProtocol
from context_engine.memory.session_memory.langchain_history_adapter import LCMessageHistoryAdapter
from context_engine.models.execution_warning import WARN_KB_LOAD_FAILED, WARN_SESSION_MEMORY_DEGRADED
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.protocols import PipelineStepProtocol
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine")


class SessionAndResourceLoadingStep(PipelineStepProtocol):
    """Load session memory and business resources in parallel."""

    name = "session_and_resource_loading"

    def __init__(self, context_loader: ContextLoaderProtocol, parallel_loader: ParallelLoaderProtocol):
        self.context_loader = context_loader
        self.parallel_loader = parallel_loader

    def should_run(self, context: PipelineContext) -> bool:
        return True

    async def execute(self, context: PipelineContext) -> PipelineContext:
        tracker = context.tracker
        request = context.request
        context_needs = context.context_needs

        tracker.start_stage("context_loading")
        data_type = getattr(request, "data_type", "general")

        business_resources_task = self.parallel_loader.load_all(request=request, context_needs=context_needs)
        session_memory_task = self.context_loader.load_session_context(
            business_id=request.business_id,
            session_id=request.session_id,
            user_id=request.user_id,
            data_type=data_type,
        )

        results = await asyncio.gather(business_resources_task, session_memory_task, return_exceptions=True)
        business_resources = results[0]
        session_result = results[1]

        if isinstance(business_resources, Exception):
            logger.error(
                f"Failed to load business resources: {business_resources}",
                extra={"business_id": request.business_id, "error": str(business_resources)},
            )
            business_resources = ParallelLoadResult(errors=[str(business_resources)])

        if isinstance(session_result, Exception):
            logger.error(
                f"Failed to load session memory: {session_result}",
                extra={"business_id": request.business_id, "session_id": request.session_id},
            )
            context.langchain_memory = await self._create_fallback_memory(request)
            context.session_context = None
            tracker.add_warning(
                WARN_SESSION_MEMORY_DEGRADED,
                f"Session memory load failed, using fallback: {session_result}",
                "context_loading",
                "degraded",
            )
        else:
            context.langchain_memory, context.session_context = session_result

        if hasattr(business_resources, "errors") and business_resources.errors:
            for err in business_resources.errors:
                if "kb" in str(err).lower():
                    tracker.add_warning(WARN_KB_LOAD_FAILED, str(err), "context_loading", "warning")

        context.business_resources = business_resources
        tracker.end_stage(
            "context_loading",
            metadata={
                "has_prior_context": context.session_context is not None,
                "summary_length": len(context.langchain_memory.moving_summary_buffer)
                if context.langchain_memory.moving_summary_buffer
                else 0,
                "history_message_count": len(context.langchain_memory.chat_memory.messages),
                "load_errors": business_resources.errors if hasattr(business_resources, "errors") else [],
                "load_times": business_resources.load_times if hasattr(business_resources, "load_times") else {},
                "context_needs": context_needs.model_dump() if hasattr(context_needs, "model_dump") else None,
            },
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
