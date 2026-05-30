# context_engine/di/context_engine_container.py
"""Context Engine feature container.

This file is the readable pipeline map. Responsibility-specific provider
details live in `context_engine.di.containers.*`, while named route recipes
own their profiles, executors, and processors in `context_engine.di.recipes.*`.
"""

from dependency_injector import containers, providers

from context_engine.adapters.business_service.document_scope_client import (
    BusinessServiceDocumentScopeClient,
)
from context_engine.cache.interceptor import CacheInterceptor
from context_engine.config.validator import ConfigValidator
from context_engine.di.containers import (
    AnswerQualityContainer,
    CachingContainer,
    ContextLoadingContainer,
    FusionContainer,
    LearningContainer,
    ModelRoutingContainer,
    PostTurnContainer,
)
from context_engine.di.core_infra_container import (
    CoreInfraContainer,
    validate_core_configuration,
)
from context_engine.di.mcp_server_adapter_container import MCPServerAdapterContainer
from context_engine.di.recipes import (
    ConversationalQueryContainer,
    ConversationalSemanticCacheContinuationContainer,
    StructuredExtractionContainer,
)
from context_engine.exceptions.configuration import ConfigurationError
from context_engine.pipeline.executors.kb_refinement.style_extractor import (
    StyleExtractor,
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
    model routing -> answer quality -> post-turn persistence ->
    named recipe containers -> cache interceptor recipe selection.

    Route-specific processors and executors are accessed through their recipe
    containers so the dependency boundary has one obvious path.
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

    document_scope_validator = providers.Singleton(
        BusinessServiceDocumentScopeClient,
        business_service_url=CoreInfraContainer.config.business_service.url,
        internal_service_api_key=CoreInfraContainer.config.business_service.internal_service_api_key,
        timeout=CoreInfraContainer.config.scope_validation.timeout_seconds,
    )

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
    scope_continuity_resolver = fusion.scope_continuity_resolver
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
        fast_llm=CoreInfraContainer.fast_llm,
    )
    eval_event_store = answer_quality.eval_event_store
    eval_event_writer = answer_quality.eval_event_writer
    grounding_mode_deriver = answer_quality.grounding_mode_deriver
    grounding_evidence_extractor = answer_quality.grounding_evidence_extractor
    grounding_guard = answer_quality.grounding_guard

    # Step 6: Observe-only post-turn learning handoff to Business Service.
    learning = providers.Container(
        LearningContainer,
        config=CoreInfraContainer.config,
        fast_llm=CoreInfraContainer.fast_llm,
    )
    post_turn_learning_hook = learning.post_turn_learning_hook
    post_turn_hooks = providers.List(
        eval_event_writer,
        answer_quality.semantic_grounding_eval_hook,
        post_turn_learning_hook,
    )

    # Step 7: Memory and summary persistence after the response is returned.
    post_turn = providers.Container(
        PostTurnContainer,
        config=CoreInfraContainer.config,
        post_llm_settings=CoreInfraContainer.post_llm_settings,
        session_memory_store=CoreInfraContainer.session_memory_store,
        session_checkpoint_store=CoreInfraContainer.session_checkpoint_store,
        summarization_llm=CoreInfraContainer.summarization_llm,
    )
    persistence_coordinator = post_turn.persistence_coordinator

    # Internal style extraction endpoint support.
    style_extractor = providers.Singleton(
        StyleExtractor, llm_model=CoreInfraContainer.llm
    )

    # Named route recipes. Each recipe container declares the exact capabilities
    # its route needs and owns its profile, executor stack, recipe, and processor.
    conversational_query = providers.Container(
        ConversationalQueryContainer,
        config=CoreInfraContainer.config,
        llm_settings=CoreInfraContainer.llm_settings,
        post_llm_settings=CoreInfraContainer.post_llm_settings,
        telemetry=CoreInfraContainer.telemetry_coordinator,
        context_loader=context_loader,
        parallel_context_loader=parallel_context_loader,
        mcp_context_assembler=mcp_context_assembler,
        tool_executor=mcp.tool_stage_adapter,
        prompt_builder=prompt_builder,
        scope_validator=document_scope_validator,
        context_plan_refiner=context_plan_refiner,
        context_needs_detector=context_needs_detector,
        scope_continuity_resolver=scope_continuity_resolver,
        record_context_memory_store=CoreInfraContainer.record_context_memory_store,
        default_llm=CoreInfraContainer.llm,
        refinement_llm=CoreInfraContainer.refinement_llm,
        model_selector=model_selector,
        persistence_coordinator=persistence_coordinator,
        knowledge_base_usage_tracker=knowledge_base_client,
        post_turn_hooks=post_turn_hooks,
        grounding_guard=grounding_guard,
        grounding_mode_deriver=grounding_mode_deriver,
        grounding_evidence_extractor=grounding_evidence_extractor,
    )

    conversational_semantic_cache_continuation = providers.Container(
        ConversationalSemanticCacheContinuationContainer,
        llm_settings=CoreInfraContainer.llm_settings,
        post_llm_settings=CoreInfraContainer.post_llm_settings,
        telemetry=CoreInfraContainer.telemetry_coordinator,
        default_llm=CoreInfraContainer.llm,
        model_selector=model_selector,
        persistence_coordinator=persistence_coordinator,
        knowledge_base_usage_tracker=knowledge_base_client,
        session_memory_store=CoreInfraContainer.session_memory_store,
        summarization_llm=CoreInfraContainer.summarization_llm,
        post_turn_hooks=post_turn_hooks,
        grounding_guard=grounding_guard,
        grounding_mode_deriver=grounding_mode_deriver,
        grounding_evidence_extractor=grounding_evidence_extractor,
    )

    structured_extraction = providers.Container(
        StructuredExtractionContainer,
        config=CoreInfraContainer.config,
        telemetry=CoreInfraContainer.telemetry_coordinator,
        mcp_context_assembler=mcp_context_assembler,
        tool_executor=mcp.tool_stage_adapter,
        scope_validator=document_scope_validator,
        context_needs_detector=context_needs_detector,
    )

    # Entry provider used by handler.py. Exact cache hits can bypass the service.
    cache_interceptor = providers.Singleton(
        CacheInterceptor,
        service=conversational_query.processor,
        semantic_cache_service=conversational_semantic_cache_continuation.processor,
        tiered_cache=tiered_cache,
        enabled=CoreInfraContainer.config.caching.semantic_cache.enabled,
        session_memory_store=CoreInfraContainer.session_memory_store,
        post_turn_hooks=post_turn_hooks,
        post_turn_hook_timeout_seconds=CoreInfraContainer.post_llm_settings.provided.post_turn_hook_timeout_seconds,
    )
