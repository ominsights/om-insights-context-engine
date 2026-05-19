# context_engine/di/context_engine_container.py
"""Context Engine feature container.

This file is the readable pipeline map. Responsibility-specific provider
details live in `context_engine.di.containers.*`; the parent container wires
those domains into executors, recipes, route processors, and cache interception.
"""

from dependency_injector import containers, providers

from context_engine.cache.interceptor import CacheInterceptor
from context_engine.config.validator import ConfigValidator
from context_engine.di.containers import (
    AnswerQualityContainer,
    CachingContainer,
    ContextLoadingContainer,
    FusionContainer,
    ModelRoutingContainer,
    PostTurnContainer,
)
from context_engine.di.core_infra_container import (
    CoreInfraContainer,
    validate_core_configuration,
)
from context_engine.di.mcp_server_adapter_container import MCPServerAdapterContainer
from context_engine.exceptions.configuration import ConfigurationError
from context_engine.pipeline.executors.kb_refinement.default_kb_refinement_executor import (
    DefaultKBRefinementExecutor,
)
from context_engine.pipeline.executors.kb_refinement.style_extractor import (
    StyleExtractor,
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
from context_engine.pipeline.recipes.structured_extraction import (
    StructuredExtractionRecipe,
    build_structured_extraction_pre_llm_runner,
)
from context_engine.pipeline.executors.grounding import (
    GroundingGuardExecutor,
)
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine")


def validate_container_configuration(
    container: containers.DeclarativeContainer,
) -> None:
    """Validate full Context Engine configuration (core + MCP)."""
    validate_core_configuration(container)

    try:
        ConfigValidator.validate_required_paths(container.config())
        container.llm_settings()
        container.post_llm_settings()
        mcp_servers = container.config.mcp.servers()
        if not mcp_servers:
            raise ConfigurationError(
                "MCP servers configuration is required", details={"key": "mcp.servers"}
            )
    except ConfigurationError:
        raise
    except Exception as e:
        raise ConfigurationError(
            f"Failed to validate MCP configuration: {str(e)}", details={"error": str(e)}
        )

    logger.info("Context Engine configuration validated successfully")


class ContextEngineContainer(CoreInfraContainer):
    """Orchestrates CE feature sub-containers in runtime pipeline order.

    Read top-to-bottom as the Context Engine story:
    cache policy -> MCP tools -> context loading -> prompt fusion ->
    model routing -> answer quality -> post-turn persistence -> executors ->
    named recipes -> route processors -> cache interceptor.

    Public provider names from the prior flat container are preserved as aliases
    so existing routers, handlers, tests, and bootstrap code keep working.
    """

    wiring_config = containers.WiringConfiguration(modules=["context_engine.handler"])

    # Step 0: Response and tool-result caching. CacheInterceptor wraps the service.
    caching = providers.Container(
        CachingContainer,
        config=CoreInfraContainer.config,
        redis_client=CoreInfraContainer.async_redis_client,
    )
    embedding_service = caching.embedding_service
    similarity_evaluator = caching.similarity_evaluator
    mcp_tool_cache = caching.mcp_tool_cache
    exact_match_cache = caching.exact_match_cache
    session_semantic_cache = caching.session_semantic_cache
    cache_stats = caching.cache_stats
    tiered_cache = caching.tiered_cache

    # Step 1: Tool discovery, selection, preparation, execution, and recovery.
    mcp = providers.Container(
        MCPServerAdapterContainer,
        config=CoreInfraContainer.config.mcp,
        tool_cache=mcp_tool_cache,
        shared_llm=CoreInfraContainer.fast_llm,
    )

    # Step 2: Session memory, cross-session checkpoints, and Business Service KB context.
    context_loading = providers.Container(
        ContextLoadingContainer,
        config=CoreInfraContainer.config,
        post_llm_settings=CoreInfraContainer.post_llm_settings,
        session_memory_store=CoreInfraContainer.session_memory_store,
        session_checkpoint_store=CoreInfraContainer.session_checkpoint_store,
        llm=CoreInfraContainer.llm,
    )
    knowledge_base_client = context_loading.knowledge_base_client
    parallel_context_loader = context_loading.parallel_context_loader
    context_loader = context_loading.context_loader

    # Step 3: Context planning, MCP context assembly, prompt composition, and budgets.
    fusion = providers.Container(
        FusionContainer,
        config=CoreInfraContainer.config,
        fast_llm=CoreInfraContainer.fast_llm,
    )
    prompt_composer = fusion.prompt_composer
    message_builder = fusion.message_builder
    smart_context_manager = fusion.smart_context_manager
    prompt_builder = fusion.prompt_builder
    context_plan_refiner = fusion.context_plan_refiner
    context_needs_detector = fusion.context_needs_detector
    active_focus_resolver = fusion.active_focus_resolver
    mcp_context_assembler = fusion.mcp_context_assembler

    # Step 4: Request-aware model selection. Provider clients stay in CoreInfraContainer.
    model_routing = providers.Container(
        ModelRoutingContainer,
        llm_settings=CoreInfraContainer.llm_settings,
        default_model=CoreInfraContainer.llm,
        fast_model=CoreInfraContainer.fast_llm,
        strong_model=CoreInfraContainer.strong_llm,
    )
    model_selector = model_routing.model_selector

    # Step 5: Grounding guard and eval-event telemetry.
    answer_quality = providers.Container(
        AnswerQualityContainer,
        config=CoreInfraContainer.config,
        mongo_adapter=CoreInfraContainer.mongo_adapter,
    )
    eval_event_store = answer_quality.eval_event_store
    eval_event_writer = answer_quality.eval_event_writer
    grounding_mode_deriver = answer_quality.grounding_mode_deriver
    grounding_evidence_extractor = answer_quality.grounding_evidence_extractor
    grounding_guard = answer_quality.grounding_guard
    grounding_guard_executor = providers.Singleton(
        GroundingGuardExecutor,
        grounding_guard=grounding_guard,
        grounding_mode_deriver=grounding_mode_deriver,
        grounding_evidence_extractor=grounding_evidence_extractor,
    )
    post_turn_hooks = providers.List(eval_event_writer)

    # Step 6: Memory and summary persistence after the response is returned.
    post_turn = providers.Container(
        PostTurnContainer,
        config=CoreInfraContainer.config,
        post_llm_settings=CoreInfraContainer.post_llm_settings,
        session_memory_store=CoreInfraContainer.session_memory_store,
        session_checkpoint_store=CoreInfraContainer.session_checkpoint_store,
        summarization_llm=CoreInfraContainer.summarization_llm,
    )
    persistence_coordinator = post_turn.persistence_coordinator

    # Recipe-owned Pre-LLM profiles. Each route composes the profile it needs.
    conversational_query_pre_llm_runner = providers.Singleton(
        build_conversational_query_pre_llm_runner,
        context_loader=context_loader,
        parallel_loader=parallel_context_loader,
        mcp_assembler=mcp_context_assembler,
        tool_executor=mcp.tool_stage_adapter,
        prompt_builder=prompt_builder,
        context_plan_refiner=context_plan_refiner,
        context_needs_detector=context_needs_detector,
        active_focus_resolver=active_focus_resolver,
    )
    structured_extraction_pre_llm_runner = providers.Singleton(
        build_structured_extraction_pre_llm_runner,
        mcp_assembler=mcp_context_assembler,
        tool_executor=mcp.tool_stage_adapter,
        context_needs_detector=context_needs_detector,
    )

    # LLM synthesis executor with request-aware model routing.
    llm_executor = providers.Singleton(
        DefaultLLMExecutor,
        llm_model=CoreInfraContainer.llm,
        timeout_seconds=CoreInfraContainer.llm_settings.provided.timeout_seconds,
        model_selector=model_selector,
    )

    # Optional KB template/exemplar refinement executor, fail-open to pass 1.
    kb_refinement_executor = providers.Singleton(
        DefaultKBRefinementExecutor,
        llm_model=CoreInfraContainer.refinement_llm,
        timeout_seconds=CoreInfraContainer.config.kb_refinement.timeout_seconds,
        min_response_chars=CoreInfraContainer.config.kb_refinement.min_response_chars,
        template_max_tokens=CoreInfraContainer.config.kb_refinement.template_max_tokens,
        evidence_max_tokens=CoreInfraContainer.config.kb_refinement.evidence_max_tokens,
        max_templates=CoreInfraContainer.config.kb_refinement.max_templates,
        max_exemplars=CoreInfraContainer.config.kb_refinement.max_exemplars,
        max_checklists=CoreInfraContainer.config.kb_refinement.max_checklists,
    )

    # Internal style extraction endpoint support.
    style_extractor = providers.Singleton(
        StyleExtractor, llm_model=CoreInfraContainer.llm
    )

    # Non-blocking post-turn persistence executor, KB usage tracking, and hooks.
    post_llm_executor = providers.Singleton(
        DefaultPostLLMExecutor,
        persistence_coordinator=persistence_coordinator,
        timeout_seconds=CoreInfraContainer.post_llm_settings.provided.timeout_seconds,
        kb_usage_tracker=knowledge_base_client,
        max_inflight_tasks=CoreInfraContainer.post_llm_settings.provided.max_inflight_tasks,
        kb_usage_timeout_seconds=CoreInfraContainer.post_llm_settings.provided.kb_usage_timeout_seconds,
        dispatch_mode=CoreInfraContainer.post_llm_settings.provided.dispatch_mode,
        post_turn_hooks=post_turn_hooks,
        post_turn_hook_timeout_seconds=CoreInfraContainer.post_llm_settings.provided.post_turn_hook_timeout_seconds,
    )

    # Named route recipes. Each public route resolves to exactly one recipe.
    conversational_query_recipe = providers.Singleton(
        ConversationalQueryRecipe,
        pre_llm_runner=conversational_query_pre_llm_runner,
        llm_executor=llm_executor,
        post_llm_executor=post_llm_executor,
        kb_refinement_executor=kb_refinement_executor,
        grounding_guard_executor=grounding_guard_executor,
        session_memory_store=CoreInfraContainer.session_memory_store,
        summarization_language_model=CoreInfraContainer.summarization_llm,
    )
    structured_extraction_recipe = providers.Singleton(
        StructuredExtractionRecipe,
        pre_llm_runner=structured_extraction_pre_llm_runner,
    )

    # Route processors. The compatibility alias `context_engine_service` is the
    # conversational query processor used by `/v1/context-engine`.
    context_engine_service = providers.Singleton(
        RecipeRequestProcessor,
        recipe=conversational_query_recipe,
        telemetry=CoreInfraContainer.telemetry_coordinator,
    )
    structured_extraction_processor = providers.Singleton(
        RecipeRequestProcessor,
        recipe=structured_extraction_recipe,
        telemetry=CoreInfraContainer.telemetry_coordinator,
    )

    # Entry provider used by handler.py. Exact cache hits can bypass the service.
    cache_interceptor = providers.Singleton(
        CacheInterceptor,
        service=context_engine_service,
        tiered_cache=tiered_cache,
        enabled=CoreInfraContainer.config.caching.semantic_cache.enabled,
        session_memory_store=CoreInfraContainer.session_memory_store,
        post_turn_hooks=post_turn_hooks,
        post_turn_hook_timeout_seconds=CoreInfraContainer.post_llm_settings.provided.post_turn_hook_timeout_seconds,
    )
