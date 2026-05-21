"""Prompt-fusion and deterministic context-planning providers."""

from dependency_injector import containers, providers

from context_engine.di.infra.config_values import as_bool, get_config_value
from context_engine.fusion.planning.context_needs_detector import DeterministicContextNeedsDetector
from context_engine.fusion.planning.context_plan_refiner import ContextPlanRefiner
from context_engine.fusion.assembly.mcp_context_assembler import DefaultMCPContextAssembler
from context_engine.fusion.prompt.message_builder import DefaultMessageBuilder
from context_engine.fusion.prompt.prompt_builder import PromptBuilder
from context_engine.fusion.prompt.prompt_composer import PromptComposer
from context_engine.fusion.optimization.smart_context_manager import SmartContextManager
from context_engine.scope import ScopeContinuityResolver


def provide_context_plan_refiner(config, fast_llm):
    """Create the optional LLM context-plan refiner using the fast decision-model role."""
    min_confidence = float(get_config_value(config, "context_plan_refinement.min_confidence", 0.6) or 0.6)
    max_history_messages = int(get_config_value(config, "context_plan_refinement.max_history_messages", 4) or 4)
    timeout_seconds = float(get_config_value(config, "context_plan_refinement.timeout_seconds", 2) or 2)
    max_effective_query_chars = int(
        get_config_value(config, "context_plan_refinement.max_effective_query_chars", 600) or 600
    )

    return ContextPlanRefiner(
        language_model=fast_llm,
        min_confidence=min_confidence,
        max_history_messages=max_history_messages,
        timeout_seconds=timeout_seconds,
        max_effective_query_chars=max_effective_query_chars,
    )


def provide_context_needs_detector(config):
    """Create the deterministic pre-load context needs detector."""
    cross_session_enabled = as_bool(get_config_value(config, "context_needs.cross_session.enabled", True), True)
    kb_candidate_detection_enabled = as_bool(
        get_config_value(config, "context_needs.kb_candidate_detection.enabled", True),
        True,
    )

    return DeterministicContextNeedsDetector(
        cross_session_enabled=cross_session_enabled,
        kb_candidate_detection_enabled=kb_candidate_detection_enabled,
    )


class FusionContainer(containers.DeclarativeContainer):
    """Owns context strategy, prompt composition, and token-budget fusion."""

    wiring_config = containers.WiringConfiguration()

    config = providers.Configuration()
    fast_llm = providers.Dependency()

    prompt_composer = providers.Singleton(PromptComposer.from_yaml)

    message_builder = providers.Singleton(
        DefaultMessageBuilder,
        prompt_composer=prompt_composer,
        use_domain_overlays=providers.Callable(
            lambda value: as_bool(value, False),
            config.prompt.domain_overlays.enabled,
        ),
    )

    smart_context_manager = providers.Singleton(
        SmartContextManager,
        reranker=None,
        token_counter=None,
        max_tokens=config.performance.max_context_tokens,
        apply_strategy_budgets=config.context_strategy.apply_budgets,
        summary_budget_floor_tokens=config.memory.adaptive_summary.hard_cap_tokens,
    )

    prompt_builder = providers.Singleton(
        PromptBuilder,
        message_builder=message_builder,
        context_manager=smart_context_manager,
    )

    context_plan_refiner = providers.Singleton(
        provide_context_plan_refiner,
        config=config,
        fast_llm=fast_llm,
    )

    context_needs_detector = providers.Singleton(
        provide_context_needs_detector,
        config=config,
    )

    scope_continuity_resolver = providers.Singleton(ScopeContinuityResolver)
    mcp_context_assembler = providers.Singleton(DefaultMCPContextAssembler)
