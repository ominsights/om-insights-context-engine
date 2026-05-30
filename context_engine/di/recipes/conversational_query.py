"""Dependency wiring for the conversational query recipe."""

from dependency_injector import containers, providers

from context_engine.pipeline.executors.grounding import GroundingGuardExecutor
from context_engine.pipeline.executors.kb_refinement.default_kb_refinement_executor import (
    DefaultKBRefinementExecutor,
)
from context_engine.pipeline.executors.llm.default_llm_executor import (
    DefaultLLMExecutor,
)
from context_engine.pipeline.executors.post_llm.default_post_llm_executor import (
    DefaultPostLLMExecutor,
)
from context_engine.pipeline.processor import RecipeRequestProcessor
from context_engine.pipeline.recipes.conversational_query import (
    ConversationalQueryRecipe,
    build_conversational_query_pre_llm_runner,
)


class ConversationalQueryContainer(containers.DeclarativeContainer):
    """Owns the full conversational-query route recipe and its executor stack."""

    wiring_config = containers.WiringConfiguration()

    config = providers.Configuration()
    llm_settings = providers.Dependency()
    post_llm_settings = providers.Dependency()
    telemetry = providers.Dependency()

    context_loader = providers.Dependency()
    parallel_context_loader = providers.Dependency()
    mcp_context_assembler = providers.Dependency()
    tool_executor = providers.Dependency()
    prompt_builder = providers.Dependency()
    scope_validator = providers.Dependency()
    context_plan_refiner = providers.Dependency()
    context_needs_detector = providers.Dependency()
    scope_continuity_resolver = providers.Dependency()
    record_context_memory_store = providers.Dependency()

    default_llm = providers.Dependency()
    refinement_llm = providers.Dependency()
    model_selector = providers.Dependency()

    persistence_coordinator = providers.Dependency()
    knowledge_base_usage_tracker = providers.Dependency()
    post_turn_hooks = providers.Dependency()

    grounding_guard = providers.Dependency()
    grounding_mode_deriver = providers.Dependency()
    grounding_evidence_extractor = providers.Dependency()

    pre_llm_runner = providers.Singleton(
        build_conversational_query_pre_llm_runner,
        context_loader=context_loader,
        parallel_loader=parallel_context_loader,
        mcp_assembler=mcp_context_assembler,
        tool_executor=tool_executor,
        prompt_builder=prompt_builder,
        scope_validator=scope_validator,
        context_plan_refiner=context_plan_refiner,
        context_needs_detector=context_needs_detector,
        scope_continuity_resolver=scope_continuity_resolver,
        record_context_memory_store=record_context_memory_store,
        scope_validation_enabled=config.scope_validation.enabled,
        record_context_memory_enabled=config.record_context_memory.enabled,
        record_context_memory_max_payload_chars=config.record_context_memory.max_payload_chars,
    )

    llm_executor = providers.Singleton(
        DefaultLLMExecutor,
        llm_model=default_llm,
        timeout_seconds=llm_settings.provided.timeout_seconds,
        model_selector=model_selector,
    )

    kb_refinement_executor = providers.Singleton(
        DefaultKBRefinementExecutor,
        llm_model=refinement_llm,
        timeout_seconds=config.kb_refinement.timeout_seconds,
        min_response_chars=config.kb_refinement.min_response_chars,
        template_max_tokens=config.kb_refinement.template_max_tokens,
        evidence_max_tokens=config.kb_refinement.evidence_max_tokens,
        max_templates=config.kb_refinement.max_templates,
        max_exemplars=config.kb_refinement.max_exemplars,
        max_checklists=config.kb_refinement.max_checklists,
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
        ConversationalQueryRecipe,
        pre_llm_runner=pre_llm_runner,
        llm_executor=llm_executor,
        post_llm_executor=post_llm_executor,
        kb_refinement_executor=kb_refinement_executor,
        grounding_guard_executor=grounding_guard_executor,
    )

    processor = providers.Singleton(
        RecipeRequestProcessor,
        recipe=recipe,
        telemetry=telemetry,
    )
