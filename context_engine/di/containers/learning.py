"""Post-turn learning providers."""

from dependency_injector import containers, providers

from context_engine.adapters.business_service.learning_observation_client import (
    BusinessServiceLearningObservationClient,
)
from context_engine.learning import PostTurnLearningHook


class LearningContainer(containers.DeclarativeContainer):
    """Owns observe-only learning extraction and Business Service handoff."""

    wiring_config = containers.WiringConfiguration()

    config = providers.Configuration()
    fast_llm = providers.Dependency()

    learning_observation_client = providers.Singleton(
        BusinessServiceLearningObservationClient,
        business_service_url=config.business_service.url,
        internal_service_api_key=config.business_service.internal_service_api_key,
        timeout=config.post_turn_learning.timeout_seconds,
    )

    post_turn_learning_hook = providers.Singleton(
        PostTurnLearningHook,
        learning_client=learning_observation_client,
        llm_model=fast_llm,
        enabled=config.post_turn_learning.enabled,
        mode=config.post_turn_learning.mode,
        timeout_seconds=config.post_turn_learning.timeout_seconds,
        max_input_chars=config.post_turn_learning.max_input_chars,
        max_candidates=config.post_turn_learning.max_candidates,
    )
