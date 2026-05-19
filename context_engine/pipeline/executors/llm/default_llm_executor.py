# context_engine/pipeline/executors/llm/default_llm_executor.py
"""
Default LLM executor implementation.

Handles language model invocation with timeout handling and token tracking.
"""

import asyncio
from typing import Any, List, Dict, Optional

from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import BaseMessage

from context_engine.pipeline.executors.llm.protocols import ModelSelectorProtocol
from context_engine.pipeline.executors.protocols import LLMExecutorProtocol
from context_engine.exceptions.service import LLMInvocationError
from context_engine.pipeline.executors.llm.models import ModelSelectionResult
from context_engine.models.phase_results import LLMResult
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine")


class DefaultLLMExecutor(LLMExecutorProtocol):
    """
    Default implementation of LLM invocation.

    Handles:
    - LLM invocation with configurable timeout
    - Token usage extraction
    - Error handling and logging

    To swap LLM provider:
            class AnthropicLLMExecutor(LLMExecutorProtocol):
                    def __init__(self, client: AnthropicClient, timeout: int = 60):
                            self.client = client
                            self.timeout = timeout

                    async def execute(self, messages, context, tracker) -> LLMResult:
                            # Use Anthropic API instead
                            response = await self.client.messages.create(...)
                            return LLMResult(response_text=response.content, token_usage=...)
    """

    def __init__(
        self,
        llm_model: BaseLanguageModel,
        timeout_seconds: int = 60,
        model_selector: Optional[ModelSelectorProtocol] = None,
    ):
        """
        Initialize the LLM executor.

        Args:
                llm_model: LangChain-compatible language model
                timeout_seconds: Timeout for LLM invocation (default: 60s)
        """
        self.llm_model = llm_model
        self.timeout_seconds = timeout_seconds
        self.model_selector = model_selector

    async def execute(
        self, messages: List[BaseMessage], context: Any, tracker: Any
    ) -> LLMResult:
        """
        Invoke the selected LLM.

        Args:
                messages: Final prompt messages for LLM
                context: MCPContext for configuration access
                tracker: Telemetry tracker for observability

        Returns:
                LLMResult containing response text and token usage

        Raises:
                LLMInvocationError: If LLM invocation fails or times out
        """
        tracker.start_stage("llm_invocation")
        selection = self._default_model_selection(None)

        try:
            # Check if execution policy overrides max_tokens
            policy = getattr(context, "policy", None)
            selection = self._select_model(policy)
            llm = selection.model
            if policy and policy.max_response_tokens:
                # Bind max_tokens override for this invocation only
                llm = llm.bind(max_tokens=policy.max_response_tokens)
            self._record_model_selection(context, selection)

            # Invoke LLM with timeout (run in thread to not block event loop)
            llm_response = await asyncio.wait_for(
                asyncio.to_thread(
                    llm.invoke,
                    messages,
                    config=getattr(context, "langchain_config", None),
                ),
                timeout=selection.timeout_seconds,
            )
        except asyncio.TimeoutError:
            timeout_seconds = selection.timeout_seconds
            logger.error(
                f"LLM invocation timed out after {timeout_seconds}s",
                extra={"timeout_seconds": timeout_seconds},
            )
            tracker.end_stage("llm_invocation", metadata={"error": "timeout"})
            raise LLMInvocationError(
                message=f"LLM invocation timed out after {timeout_seconds}s",
                stage="llm_invocation",
                component="DefaultLLMExecutor",
                details={"timeout_seconds": timeout_seconds},
            )
        except Exception as e:
            logger.error(
                f"LLM invocation failed: {str(e)}",
                extra={"error_type": type(e).__name__},
            )
            tracker.end_stage("llm_invocation", metadata={"error": str(e)})
            error_text = str(e).lower()
            details = {"error_type": type(e).__name__}
            if "insufficient_quota" in error_text:
                details["provider_failure_code"] = "INSUFFICIENT_QUOTA"
            elif (
                "rate limit" in error_text
                or "ratelimit" in error_text
                or "throttl" in error_text
            ):
                details["provider_failure_code"] = "RATE_LIMITED"
            raise LLMInvocationError(
                message=f"LLM invocation failed: {str(e)}",
                details=details,
                stage="llm_invocation",
                component="DefaultLLMExecutor",
                cause=e,
            )

        # Extract response text (ensure never None)
        response_text = getattr(llm_response, "content", str(llm_response)) or ""

        # Extract token usage
        token_usage = self._extract_token_usage(llm_response)
        tracker.record_metric("token_usage", token_usage)

        tracker.end_stage(
            "llm_invocation",
            metadata={
                "response_length": len(response_text) if response_text else 0,
                "token_usage": token_usage,
                "llm_tier": selection.tier,
                "llm_model_label": selection.label,
                "llm_timeout_seconds": selection.timeout_seconds,
            },
        )

        return LLMResult(response_text=response_text, token_usage=token_usage)

    def _select_model(self, policy: Optional[Any]) -> ModelSelectionResult:
        if self.model_selector:
            return self.model_selector.select(policy)
        return self._default_model_selection(policy)

    def _default_model_selection(self, policy: Optional[Any]) -> ModelSelectionResult:
        return ModelSelectionResult(
            model=self.llm_model,
            tier=str(getattr(policy, "llm_tier", None) or "standard"),
            timeout_seconds=float(self.timeout_seconds),
            label="default",
        )

    @staticmethod
    def _record_model_selection(context: Any, selection: ModelSelectionResult) -> None:
        strategy = getattr(context, "context_strategy", None)
        if strategy and hasattr(strategy, "mark_actual"):
            strategy.mark_actual(
                llm_tier=selection.tier,
                llm_model_label=selection.label,
                llm_timeout_seconds=selection.timeout_seconds,
            )

    def _extract_token_usage(self, llm_response: Any) -> Dict[str, int]:
        """Extract token usage from LLM response."""
        token_usage = {"input": 0, "output": 0, "total": 0}

        if hasattr(llm_response, "usage_metadata"):
            usage = llm_response.usage_metadata
            if isinstance(usage, dict):
                token_usage["input"] = (
                    usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0
                )
                token_usage["output"] = (
                    usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0
                )
                token_usage["total"] = (
                    usage.get(
                        "total_tokens", token_usage["input"] + token_usage["output"]
                    )
                    or 0
                )
            else:
                token_usage["input"] = (
                    getattr(usage, "input_tokens", getattr(usage, "prompt_tokens", 0))
                    or 0
                )
                token_usage["output"] = (
                    getattr(
                        usage, "output_tokens", getattr(usage, "completion_tokens", 0)
                    )
                    or 0
                )
                token_usage["total"] = (
                    getattr(
                        usage,
                        "total_tokens",
                        token_usage["input"] + token_usage["output"],
                    )
                    or 0
                )

        return token_usage
