"""Semantic session-cache continuation step for conversational query recipes."""

from types import SimpleNamespace
from typing import Any

from langchain_classic.memory import ConversationSummaryBufferMemory
from langchain_core.messages import HumanMessage, SystemMessage

from context_engine.adapters.mcp_server.postprocessing.tool_result_prompt_safety import (
    prompt_safe_tool_result_text,
)
from context_engine.memory.session_memory.langchain_history_adapter import (
    LCMessageHistoryAdapter,
)
from context_engine.models.execution_policy import ExecutionPolicy
from context_engine.models.mcp_response import InternalResponseBundle
from context_engine.models.phase_results import PreLLMResult
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.protocols import PipelineStepProtocol, StepContract
from context_engine.pipeline.response_builder import (
    build_public_response,
    cache_context_trace,
)
from context_engine.pipeline.executors.grounding import (
    GroundingGuardExecutor,
)
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine")


class SemanticCacheContinuationStep(PipelineStepProtocol):
    """Continue a conversational query from a semantic session-cache hit."""

    name = "semantic_cache_continuation"
    contract = StepContract(
        name=name,
        requires=frozenset({"request", "tracker"}),
        provides=frozenset({"response_bundle"}),
        stage_name="session_cache_prompt",
    )

    def __init__(
        self,
        *,
        llm_executor: Any,
        post_llm_executor: Any,
        session_memory_store: Any,
        summarization_language_model: Any,
        grounding_guard_executor: GroundingGuardExecutor,
    ):
        self.llm_executor = llm_executor
        self.post_llm_executor = post_llm_executor
        self.session_memory_store = session_memory_store
        self.summarization_language_model = summarization_language_model
        self.grounding_guard_executor = grounding_guard_executor

    def should_run(self, context: PipelineContext) -> bool:
        metadata = getattr(context.request, "metadata", None) or {}
        return context.response_bundle is None and bool(
            metadata.get("session_cache_payload")
        )

    async def execute(self, context: PipelineContext) -> PipelineContext:
        request = context.request
        tracker = context.tracker
        session_payload = (getattr(request, "metadata", None) or {}).get(
            "session_cache_payload"
        ) or {}

        tracker.start_stage("session_cache_prompt")

        cached_response = session_payload.get("response", "")
        cached_tool_results = session_payload.get("tool_results", [])

        context_parts = []
        for cached_tool_result in cached_tool_results:
            content = prompt_safe_tool_result_text(cached_tool_result)
            if content:
                context_parts.append(content)

        context_block = "\n\n".join(context_parts[:20])
        messages = [
            SystemMessage(
                content=(
                    "You are a professional AI assistant. The user is continuing a conversation. "
                    "Use the following context from earlier in this session to answer their new question. "
                    "If the context doesn't fully answer the question, say so honestly."
                )
            ),
            SystemMessage(
                content=f"CACHED CONTEXT FROM THIS SESSION:\n{context_block}"
            ),
            SystemMessage(
                content=f"PREVIOUS RESPONSE ON THIS TOPIC:\n{cached_response[:2000]}"
            ),
            HumanMessage(content=request.query),
        ]

        tracker.end_stage(
            "session_cache_prompt", metadata={"cached_chunks": len(cached_tool_results)}
        )

        cache_strategy = cache_context_trace(
            cache_tier="semantic",
            cache_hit=True,
            base=session_payload.get("context_strategy"),
            recipe_name=context.recipe_name,
        )
        cache_strategy.mark_actual(tools_skipped=True)
        semantic_cache_context = SimpleNamespace(
            policy=ExecutionPolicy.from_metadata(request.metadata or {}),
            context_strategy=cache_strategy,
            langchain_config=None,
        )

        llm_result = await self.llm_executor.execute(
            messages, semantic_cache_context, tracker
        )
        grounding_result = await self.grounding_guard_executor.run(
            request=request,
            llm_result=llm_result,
            context_strategy=cache_strategy,
            mcp_context=semantic_cache_context,
            tool_messages=cached_tool_results,
            tool_stage_summary={},
            response_mode=session_payload.get("response_mode", "auto"),
            pass1_response_text=None,
            tracker=tracker,
            cache_tier="semantic",
        )

        try:
            cache_memory = None
            if (
                request.session_id
                and self.session_memory_store
                and self.summarization_language_model
            ):
                history_adapter = LCMessageHistoryAdapter(
                    store=self.session_memory_store,
                    business_id=request.business_id,
                    session_id=request.session_id,
                    user_id=request.user_id,
                )
                cache_memory = ConversationSummaryBufferMemory(
                    llm=self.summarization_language_model,
                    chat_memory=history_adapter,
                    return_messages=True,
                    max_token_limit=1600,
                )
            elif request.session_id:
                logger.warning(
                    "Session-cache post-LLM memory dependencies missing; persistence may skip"
                )

            synthetic_mcp_context = SimpleNamespace(
                request=request,
                session_id=request.session_id,
                conversation_id=request.conversation_id,
                kb_context=None,
                context_strategy=cache_strategy,
                response_mode=session_payload.get("response_mode", "auto"),
                _tool_stage_summary={},
                policy=semantic_cache_context.policy,
                grounding_guard_result=GroundingGuardExecutor.result_to_dict(
                    grounding_result
                ),
            )
            synthetic_pre_llm = PreLLMResult(
                final_messages=[],
                mcp_context=synthetic_mcp_context,
                langchain_memory=cache_memory,
                session_context=None,
                debug_logs=["Session cache hit - Pre-LLM profile skipped"],
            )
            await self.post_llm_executor.execute(
                request, llm_result, synthetic_pre_llm, tracker
            )
        except Exception as e:
            logger.warning(f"Session-cache post-LLM dispatch failed (non-fatal): {e}")

        tracker.record_metric("token_usage", llm_result.token_usage)
        tracker.complete(
            response=llm_result.response_text,
            status="success",
            metadata={"session_cache_hit": True},
        )

        public = build_public_response(
            request=request,
            tracker=tracker,
            response_text=llm_result.response_text,
            response_mode=session_payload.get("response_mode", "auto"),
            context_strategy=cache_strategy.to_response_dict(),
            debug_logs=["Session cache hit - Pre-LLM profile skipped"]
            if request.debug
            else [],
            tool_results=cached_tool_results,
            combined_token_usage=llm_result.token_usage,
        )
        context.response_bundle = InternalResponseBundle(
            public=public,
            tool_messages=[],
            grounding_guard_result=GroundingGuardExecutor.result_to_dict(
                grounding_result
            ),
        )
        return context
