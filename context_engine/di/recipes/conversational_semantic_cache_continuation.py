"""Dependency wiring for the conversational semantic-cache continuation recipe."""

from dependency_injector import containers, providers

from context_engine.pipeline.executors.grounding import GroundingGuardExecutor
from context_engine.pipeline.executors.llm.default_llm_executor import (
    DefaultLLMExecutor,
)
from context_engine.pipeline.executors.post_llm.default_post_llm_executor import (
    DefaultPostLLMExecutor,
)
from context_engine.pipeline.processor import RecipeRequestProcessor
from context_engine.pipeline.recipes.conversational_semantic_cache_continuation import (
    ConversationalSemanticCacheContinuationRecipe,
    build_conversational_semantic_cache_pre_llm_runner,
)


class ConversationalSemanticCacheContinuationContainer(
    containers.DeclarativeContainer
):
    """Owns the semantic-cache hit variant of the conversational query route."""

    wiring_config = containers.WiringConfiguration()

    llm_settings = providers.Dependency()
    post_llm_settings = providers.Dependency()
    telemetry = providers.Dependency()

    default_llm = providers.Dependency()
    model_selector = providers.Dependency()

    persistence_coordinator = providers.Dependency()
    knowledge_base_usage_tracker = providers.Dependency()
    session_memory_store = providers.Dependency()
    summarization_llm = providers.Dependency()
    post_turn_hooks = providers.Dependency()

    grounding_guard = providers.Dependency()
    grounding_mode_deriver = providers.Dependency()
    grounding_evidence_extractor = providers.Dependency()

    pre_llm_runner = providers.Singleton(
        build_conversational_semantic_cache_pre_llm_runner,
        session_memory_store=session_memory_store,
        summarization_language_model=summarization_llm,
    )

    llm_executor = providers.Singleton(
        DefaultLLMExecutor,
        llm_model=default_llm,
        timeout_seconds=llm_settings.provided.timeout_seconds,
        model_selector=model_selector,
    )

    grounding_guard_executor = providers.Singleton(
        GroundingGuardExecutor,
        grounding_guard=grounding_guard,
        grounding_mode_deriver=grounding_mode_deriver,
        grounding_evidence_extractor=grounding_evidence_extractor,
    )

    post_llm_executor = providers.Singleton(
        DefaultPostLLMExecutor,
        persistence_coordinator=persistence_coordinator,
        timeout_seconds=post_llm_settings.provided.timeout_seconds,
        kb_usage_tracker=knowledge_base_usage_tracker,
        max_inflight_tasks=post_llm_settings.provided.max_inflight_tasks,
        kb_usage_timeout_seconds=post_llm_settings.provided.kb_usage_timeout_seconds,
        dispatch_mode=post_llm_settings.provided.dispatch_mode,
        post_turn_hooks=post_turn_hooks,
        post_turn_hook_timeout_seconds=post_llm_settings.provided.post_turn_hook_timeout_seconds,
    )

    recipe = providers.Singleton(
        ConversationalSemanticCacheContinuationRecipe,
        pre_llm_runner=pre_llm_runner,
        llm_executor=llm_executor,
        post_llm_executor=post_llm_executor,
        grounding_guard_executor=grounding_guard_executor,
    )

    processor = providers.Singleton(
        RecipeRequestProcessor,
        recipe=recipe,
        telemetry=telemetry,
    )
