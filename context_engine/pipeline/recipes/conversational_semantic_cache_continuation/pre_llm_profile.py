"""Pre-LLM profile for conversational semantic-cache continuations."""

from typing import Any

from context_engine.pipeline.runner import PipelineRunner
from context_engine.pipeline.steps.pre_llm import SemanticCacheContextStep


def build_conversational_semantic_cache_pre_llm_runner(
    *,
    session_memory_store: Any,
    summarization_language_model: Any,
) -> PipelineRunner:
    """Build prompt-ready context from a validated semantic-cache hit."""

    return PipelineRunner(
        name="conversational_semantic_cache_pre_llm",
        steps=[
            SemanticCacheContextStep(
                session_memory_store=session_memory_store,
                summarization_language_model=summarization_language_model,
            ),
        ],
    )
