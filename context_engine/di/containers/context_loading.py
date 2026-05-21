"""Context-loading providers for session memory, KB, and cross-session context."""

from dependency_injector import containers, providers

from context_engine.adapters.business_service.knowledge_base_client import BusinessServiceKnowledgeBaseClient
from context_engine.config.settings import PostLLMSettings
from context_engine.memory.context_loading.context_loader import ContextLoader
from context_engine.memory.context_loading.parallel_context_loader import ParallelContextLoader


class ContextLoadingContainer(containers.DeclarativeContainer):
    """Owns all pre-LLM context sources before tool execution and prompt fusion."""

    wiring_config = containers.WiringConfiguration()

    config = providers.Configuration()
    post_llm_settings = providers.Dependency(instance_of=PostLLMSettings)
    session_memory_store = providers.Dependency()
    session_checkpoint_store = providers.Dependency()
    llm = providers.Dependency()

    knowledge_base_client = providers.Singleton(
        BusinessServiceKnowledgeBaseClient,
        business_service_url=config.business_service.url,
        internal_service_api_key=config.business_service.internal_service_api_key,
        timeout=config.kb.resolve_timeout,
        default_token_budget=config.kb.default_token_budget,
        auto_apply_token_budget=config.kb.auto_apply_token_budget,
        auto_apply_max_entries=config.kb.auto_apply_max_entries,
        kb_usage_timeout=post_llm_settings.provided.kb_usage_timeout_seconds,
    )

    parallel_context_loader = providers.Singleton(
        ParallelContextLoader,
        session_checkpoint_store=session_checkpoint_store,
        knowledge_base_client=knowledge_base_client,
        timeout=2.0,
        cross_session_enabled=config.context_loading.cross_session.enabled,
        max_cross_session_checkpoints=config.context_loading.cross_session.max_checkpoints,
        kb_enabled=config.kb.enabled,
    )

    context_loader = providers.Singleton(
        ContextLoader,
        store=session_memory_store,
        language_model=llm,
        max_token_limit=config.memory.max_token_limit,
        session_checkpoint_store=session_checkpoint_store,
    )
