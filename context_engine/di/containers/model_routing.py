"""Model-routing providers for request-aware LLM selection."""

from dependency_injector import containers, providers

from context_engine.di.infra.config_values import get_config_value
from context_engine.pipeline.phases.llm.model_selector import DefaultModelSelector


def provide_model_selector(config, default_model, fast_model, strong_model):
    """Create request-policy based synthesis model selector."""
    default_timeout = float(get_config_value(config, "llm.timeout_seconds", 45) or 45)
    tier_timeouts = {
        "fast": float(get_config_value(config, "llm.tier_timeouts.fast", default_timeout) or default_timeout),
        "standard": float(get_config_value(config, "llm.tier_timeouts.standard", default_timeout) or default_timeout),
        "strong": float(get_config_value(config, "llm.tier_timeouts.strong", default_timeout) or default_timeout),
    }
    model_labels = {
        "fast": str(get_config_value(config, "llm.roles.fast.model", "fast") or "fast"),
        "standard": str(get_config_value(config, "llm.model", "standard") or "standard"),
        "strong": str(
            get_config_value(
                config,
                "llm.roles.strong.model",
                get_config_value(config, "llm.model", "strong"),
            ) or "strong"
        ),
    }
    return DefaultModelSelector(
        default_model=default_model,
        fast_model=fast_model,
        strong_model=strong_model,
        default_timeout_seconds=default_timeout,
        tier_timeouts=tier_timeouts,
        model_labels=model_labels,
    )


class ModelRoutingContainer(containers.DeclarativeContainer):
    """Owns model-choice policy while provider clients stay in CoreInfraContainer."""

    wiring_config = containers.WiringConfiguration()

    config = providers.Configuration()
    default_model = providers.Dependency()
    fast_model = providers.Dependency()
    strong_model = providers.Dependency()

    model_selector = providers.Singleton(
        provide_model_selector,
        config=config,
        default_model=default_model,
        fast_model=fast_model,
        strong_model=strong_model,
    )
