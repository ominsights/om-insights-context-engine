"""Answer-quality providers for grounding and evaluation telemetry."""

from dependency_injector import containers, providers

from context_engine.di.infra.config_values import as_bool, get_config_value
from context_engine.grounding.evaluation.event_store import MongoEvalEventStore
from context_engine.grounding.evaluation.event_writer import EvalEventWriter
from context_engine.grounding.evaluation.semantic_judge import SemanticGroundingEvalHook
from context_engine.grounding.default_guard import DefaultAnswerGroundingGuard
from context_engine.grounding.evidence_extractor import GroundingEvidenceExtractor
from context_engine.grounding.mode_deriver import GroundingModeDeriver


def provide_grounding_guard(config):
    """Create the optional answer grounding guard from YAML-backed config."""
    enabled = as_bool(get_config_value(config, "grounding_guard.enabled", True), True)
    if not enabled:
        return None
    return DefaultAnswerGroundingGuard(
        mode=str(get_config_value(config, "grounding_guard.mode", "observation") or "observation"),
        fail_open=as_bool(get_config_value(config, "grounding_guard.fail_open", True), True),
        max_response_chars=int(
            get_config_value(config, "grounding_guard.max_response_chars_for_checks", 12000) or 12000
        ),
    )


class AnswerQualityContainer(containers.DeclarativeContainer):
    """Owns post-answer grounding checks and eval-event emission."""

    wiring_config = containers.WiringConfiguration()

    config = providers.Configuration()
    mongo_adapter = providers.Dependency()
    fast_llm = providers.Dependency()

    eval_event_store = providers.Singleton(
        MongoEvalEventStore,
        mongo_adapter=mongo_adapter,
        collection_name="eval_events",
    )

    eval_event_writer = providers.Singleton(
        EvalEventWriter,
        event_store=eval_event_store,
        enabled=config.grounding_guard.enabled,
        max_answer_chars=config.grounding_guard.max_response_chars_for_checks,
        max_evidence_excerpt_chars=500,
    )

    semantic_grounding_eval_hook = providers.Singleton(
        SemanticGroundingEvalHook,
        event_store=eval_event_store,
        llm_model=fast_llm,
        enabled=config.semantic_grounding.enabled,
        mode=config.semantic_grounding.mode,
        require_policy_opt_in=config.semantic_grounding.require_policy_opt_in,
        timeout_seconds=config.semantic_grounding.timeout_seconds,
        max_evidence_chars=config.semantic_grounding.max_evidence_chars,
        max_answer_chars=config.semantic_grounding.max_answer_chars,
        max_unsupported_claims=config.semantic_grounding.max_unsupported_claims,
        evidence_extractor=providers.Singleton(
            GroundingEvidenceExtractor,
            max_evidence_chars=config.semantic_grounding.max_evidence_chars,
        ),
    )

    grounding_mode_deriver = providers.Singleton(GroundingModeDeriver)

    grounding_evidence_extractor = providers.Singleton(
        GroundingEvidenceExtractor,
        max_evidence_chars=config.grounding_guard.max_evidence_chars,
    )

    grounding_guard = providers.Singleton(provide_grounding_guard, config=config)
