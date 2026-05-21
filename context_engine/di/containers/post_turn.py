"""Post-turn persistence providers for memory and summary maintenance."""

from dependency_injector import containers, providers

from context_engine.config.settings import PostLLMSettings
from context_engine.memory.compression.compression_strategy import DefaultCompressionStrategy
from context_engine.memory.persistence.persistence_coordinator import PersistenceCoordinator


def _build_compression_strategy(
    *,
    enabled: bool,
    language_model,
    max_token_limit: int,
    compression_threshold: float,
    compression_target: float,
    compression_keep_recent: int,
    rollup_every_n_turns: int,
    keep_last_messages: int,
    max_summary_tokens: int,
    adaptive_summary_enabled: bool,
    adaptive_summary_turn_tiers,
    adaptive_summary_hard_cap_tokens: int,
):
    """Build the optional compression strategy only when memory compression is enabled."""
    if not enabled:
        return None
    return DefaultCompressionStrategy(
        language_model=language_model,
        max_token_limit=max_token_limit,
        compression_threshold=compression_threshold,
        compression_target=compression_target,
        compression_keep_recent=compression_keep_recent,
        rollup_every_n_turns=rollup_every_n_turns,
        keep_last_messages=keep_last_messages,
        max_summary_tokens=max_summary_tokens,
        adaptive_summary_enabled=adaptive_summary_enabled,
        adaptive_summary_turn_tiers=adaptive_summary_turn_tiers,
        adaptive_summary_hard_cap_tokens=adaptive_summary_hard_cap_tokens,
    )


class PostTurnContainer(containers.DeclarativeContainer):
    """Owns persistence collaborators that run after the user response returns."""

    wiring_config = containers.WiringConfiguration()

    config = providers.Configuration()
    post_llm_settings = providers.Dependency(instance_of=PostLLMSettings)
    session_memory_store = providers.Dependency()
    session_checkpoint_store = providers.Dependency()
    summarization_llm = providers.Dependency()

    compression_strategy = providers.Singleton(
        _build_compression_strategy,
        enabled=config.memory.compression_enabled,
        language_model=summarization_llm,
        max_token_limit=config.memory.max_token_limit,
        compression_threshold=config.memory.compression_threshold,
        compression_target=config.memory.compression_target,
        compression_keep_recent=config.memory.compression_keep_recent,
        rollup_every_n_turns=config.memory.rollup_every_n_turns,
        keep_last_messages=config.memory.keep_last_messages,
        max_summary_tokens=config.memory.max_summary_tokens,
        adaptive_summary_enabled=config.memory.adaptive_summary.enabled,
        adaptive_summary_turn_tiers=config.memory.adaptive_summary.turn_tiers,
        adaptive_summary_hard_cap_tokens=config.memory.adaptive_summary.hard_cap_tokens,
    )

    persistence_coordinator = providers.Singleton(
        PersistenceCoordinator,
        session_memory_store=session_memory_store,
        session_checkpoint_store=session_checkpoint_store,
        language_model=summarization_llm,
        max_token_limit=config.memory.max_token_limit,
        rollup_every_n_turns=config.memory.rollup_every_n_turns,
        keep_last_messages=config.memory.keep_last_messages,
        compression_enabled=config.memory.compression_enabled,
        compression_threshold=config.memory.compression_threshold,
        compression_target=config.memory.compression_target,
        compression_keep_recent=config.memory.compression_keep_recent,
        max_summary_tokens=config.memory.max_summary_tokens,
        compression_strategy=compression_strategy,
        summary_update_every_n_turns=config.memory.summary_update_every_n_turns,
        mongo_persist_every_n_turns=config.memory.mongo_persist_every_n_turns,
        mongo_keep_messages=config.memory.mongo_keep_messages,
        track_kb_in_summary=config.memory.track_kb_in_summary,
        session_timeout_seconds=post_llm_settings.provided.persistence.session_timeout_seconds,
        session_checkpoint_timeout_seconds=post_llm_settings.provided.persistence.session_checkpoint_timeout_seconds,
        mongo_retry_attempts=post_llm_settings.provided.persistence.mongo_retry_attempts,
        mongo_retry_backoff_seconds=post_llm_settings.provided.persistence.mongo_retry_backoff_seconds,
        max_workers=post_llm_settings.provided.persistence.max_workers,
    )
