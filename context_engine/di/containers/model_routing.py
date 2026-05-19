"""Model-routing providers for request-aware LLM selection."""

from dependency_injector import containers, providers

from context_engine.config.settings import LLMSettings
from context_engine.pipeline.executors.llm.model_selector import DefaultModelSelector


def provide_model_selector(
    llm_settings: LLMSettings, default_model, fast_model, strong_model
):
    """Create request-policy based synthesis model selector."""
    return DefaultModelSelector(
        default_model=default_model,
        fast_model=fast_model,
        strong_model=strong_model,
        default_timeout_seconds=llm_settings.timeout_seconds,
        tier_timeouts=llm_settings.tier_timeout_map(),
        model_labels=llm_settings.model_label_map(),
    )


class ModelRoutingContainer(containers.DeclarativeContainer):
    """Owns model-choice policy while provider clients stay in CoreInfraContainer."""

    wiring_config = containers.WiringConfiguration()

    llm_settings = providers.Dependency()
    default_model = providers.Dependency()
    fast_model = providers.Dependency()
    strong_model = providers.Dependency()

    model_selector = providers.Singleton(
        provide_model_selector,
        llm_settings=llm_settings,
        default_model=default_model,
        fast_model=fast_model,
        strong_model=strong_model,
    )
