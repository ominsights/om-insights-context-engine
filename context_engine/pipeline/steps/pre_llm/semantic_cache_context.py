"""Pre-LLM context builder for conversational semantic-cache continuations."""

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
from context_engine.models.mcp_context import MCPContext
from context_engine.models.phase_results import PreLLMResult
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.protocols import PipelineStepProtocol, StepContract
from context_engine.pipeline.response_builder import cache_context_trace
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine")


class SemanticCacheContextStep(PipelineStepProtocol):
    """Build prompt-ready context from a trusted semantic response-cache payload."""

    name = "semantic_cache_context"
    contract = StepContract(
        name=name,
        requires=frozenset({"request", "tracker"}),
        provides=frozenset(
            {
                "pre_llm_result",
                "mcp_context",
                "langchain_memory",
                "final_messages",
                "debug_logs",
                "context_strategy",
            }
        ),
        stage_name="session_cache_prompt",
    )

    def __init__(
        self,
        *,
        session_memory_store: Any,
        summarization_language_model: Any,
    ):
        self.session_memory_store = session_memory_store
        self.summarization_language_model = summarization_language_model

    def should_run(self, context: PipelineContext) -> bool:
        return context.response_bundle is None

    async def execute(self, context: PipelineContext) -> PipelineContext:
        request = context.request
        tracker = context.tracker
        session_payload = self._payload_from_request(request)
        cached_tool_results = self._cached_tool_results(session_payload)
        response_mode = str(session_payload.get("response_mode") or "auto")
        cached_response = str(session_payload.get("response") or "")

        tracker.start_stage("session_cache_prompt")
        try:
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
        except Exception as exc:
            tracker.end_stage(
                "session_cache_prompt",
                status="failed",
                metadata={"error": str(exc), "error_type": type(exc).__name__},
            )
            raise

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

        mcp_context = MCPContext(
            request=request,
            session_id=request.session_id,
            conversation_id=request.conversation_id,
            policy=ExecutionPolicy.from_metadata(request.metadata or {}),
            context_strategy=cache_strategy,
            response_mode=response_mode,
            kb_context=None,
            active_tools=list(request.active_tools or []),
            debug_logs=["Session cache hit - Pre-LLM profile skipped"],
        )
        mcp_context.tool_results = list(cached_tool_results)
        mcp_context._tool_stage_summary = {}

        cache_memory = self._build_cache_memory(request)
        debug_logs = ["Session cache hit - Pre-LLM profile skipped"]

        context.mcp_context = mcp_context
        context.langchain_memory = cache_memory
        context.final_messages = messages
        context.debug_logs = debug_logs
        context.context_strategy = cache_strategy
        context.response_mode = response_mode
        context.evidence_messages = list(cached_tool_results)
        context.cache_tier = "semantic"
        context.tracker_completion_metadata = {"session_cache_hit": True}
        context.pre_llm_result = PreLLMResult(
            final_messages=messages,
            mcp_context=mcp_context,
            langchain_memory=cache_memory,
            session_context=None,
            debug_logs=debug_logs,
        )
        return context

    @staticmethod
    def _payload_from_request(request: Any) -> dict[str, Any]:
        payload = (getattr(request, "metadata", None) or {}).get(
            "session_cache_payload"
        )
        if not isinstance(payload, dict):
            raise RuntimeError(
                "Semantic cache continuation requires a validated session_cache_payload"
            )
        response = payload.get("response")
        if response is not None and not isinstance(response, str):
            raise RuntimeError("Semantic cache payload field 'response' must be a string")
        context_strategy = payload.get("context_strategy")
        if context_strategy is not None and not isinstance(context_strategy, dict):
            raise RuntimeError(
                "Semantic cache payload field 'context_strategy' must be an object"
            )
        response_mode = payload.get("response_mode")
        if response_mode is not None and not isinstance(response_mode, str):
            raise RuntimeError(
                "Semantic cache payload field 'response_mode' must be a string"
            )
        return payload

    @staticmethod
    def _cached_tool_results(session_payload: dict[str, Any]) -> list[Any]:
        raw = session_payload.get("tool_results", [])
        if raw is None:
            return []
        if not isinstance(raw, list):
            raise RuntimeError("Semantic cache payload field 'tool_results' must be a list")
        return list(raw)

    def _build_cache_memory(self, request: Any) -> Any:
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
            return ConversationSummaryBufferMemory(
                llm=self.summarization_language_model,
                chat_memory=history_adapter,
                return_messages=True,
                max_token_limit=1600,
            )
        if request.session_id:
            logger.warning(
                "Session-cache post-LLM memory dependencies missing; persistence may skip"
            )
        return None
