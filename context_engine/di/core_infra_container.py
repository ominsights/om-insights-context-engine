# context_engine/di/core_infra_container.py
"""Core infrastructure container for Context Engine.

This file is the foundation map. Provider factories and deployment policy live
in `context_engine.di.infra.*` so the base container stays readable and future
service extraction has clean seams.
"""

import os

from dependency_injector import containers, providers

from context_engine.config.settings import build_llm_settings, build_post_llm_settings
from context_engine.di.infra import (
    _create_llm_from_config,
    load_runtime_overrides,
    provide_async_redis_client,
    provide_record_context_memory_store,
    provide_session_memory_store,
    validate_core_configuration,
)
from context_engine.memory.session_checkpoints.session_checkpoint_store import SessionCheckpointStore
from context_engine.observability.telemetry_coordinator import TelemetryCoordinator
from shared_layer.adapters.mongodb_adapter import MongoDBAdapter
from shared_layer.core_container import CoreContainer


class CoreInfraContainer(containers.DeclarativeContainer):
    """Base infrastructure shared by Context Engine feature wiring.

    Read top-to-bottom as the platform foundation:
    configuration -> shared clients -> Mongo/session stores ->
    async cache client -> model-provider roles -> telemetry.
    """

    # Configuration source of truth. Runtime env overlays are applied by
    # `apply_runtime_overrides()` after container instantiation.
    config = providers.Configuration()
    config.from_yaml(os.path.join(os.path.dirname(__file__), "..", "config", "context_engine_config.yaml"))
    llm_settings = providers.Singleton(build_llm_settings, config=config)
    post_llm_settings = providers.Singleton(build_post_llm_settings, config=config)

    # Shared-layer clients: Redis/Valkey, AWS helpers, and future common infra.
    core = providers.Container(CoreContainer)

    # Product/runtime stores owned by Context Engine.
    mongo_adapter = providers.Singleton(
        MongoDBAdapter,
        mongo_uri=config.mongo.uri,
        db_name=config.mongo.db_name,
    )
    session_memory_store = providers.Singleton(
        provide_session_memory_store,
        core=core,
        config=config,
    )
    record_context_memory_store = providers.Singleton(
        provide_record_context_memory_store,
        core=core,
        config=config,
    )
    session_checkpoint_store = providers.Singleton(
        SessionCheckpointStore,
        repository=mongo_adapter,
        collection_name=config.mongo.session_checkpoint_collection_name,
    )

    # Async cache client reused by cache and session collaborators.
    async_redis_client = providers.Singleton(provide_async_redis_client, core=core)

    # Named model roles. Provider construction lives in infra/llm_factory.py.
    llm = providers.Singleton(_create_llm_from_config, config=llm_settings, role="synthesis")
    fast_llm = providers.Singleton(_create_llm_from_config, config=llm_settings, role="fast")
    strong_llm = providers.Singleton(_create_llm_from_config, config=llm_settings, role="strong")
    refinement_llm = providers.Singleton(_create_llm_from_config, config=llm_settings, role="refinement")
    summarization_llm = providers.Singleton(_create_llm_from_config, config=llm_settings, role="summarization")

    telemetry_coordinator = providers.Singleton(
        TelemetryCoordinator,
        min_log_level=config.observability.min_log_level,
    )


def apply_runtime_overrides(container: containers.DeclarativeContainer) -> None:
    """Apply runtime env overrides after the container is instantiated."""
    overrides = load_runtime_overrides()
    if overrides:
        container.config.from_dict(overrides)
        for provider_name in ("llm_settings", "post_llm_settings"):
            provider = getattr(container, provider_name, None)
            if provider is not None:
                provider.reset()


__all__ = [
    "CoreInfraContainer",
    "apply_runtime_overrides",
    "validate_core_configuration",
]
