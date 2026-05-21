"""Runtime environment overlays for checked-in Context Engine YAML config."""

import os
from typing import Any, Dict

from context_engine.di.infra.deployment_guards import _validate_context_engine_mongo_database


def _set_nested(overrides: Dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    current = overrides
    for part in path[:-1]:
        current = current.setdefault(part, {})
    current[path[-1]] = value


def _copy_env(overrides: Dict[str, Any], env_name: str, path: tuple[str, ...]) -> None:
    value = os.getenv(env_name)
    if value:
        _set_nested(overrides, path, value)


def _copy_bool_env(overrides: Dict[str, Any], env_name: str, path: tuple[str, ...]) -> None:
    value = os.getenv(env_name)
    if value is None:
        return
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        _set_nested(overrides, path, True)
    elif normalized in {"0", "false", "no", "off"}:
        _set_nested(overrides, path, False)


def _copy_int_env(overrides: Dict[str, Any], env_name: str, path: tuple[str, ...]) -> None:
    value = os.getenv(env_name)
    if value is None:
        return
    try:
        _set_nested(overrides, path, int(value))
    except ValueError:
        return


def _copy_float_env(overrides: Dict[str, Any], env_name: str, path: tuple[str, ...]) -> None:
    value = os.getenv(env_name)
    if value is None:
        return
    try:
        _set_nested(overrides, path, float(value))
    except ValueError:
        return


def load_runtime_overrides() -> Dict[str, Any]:
    """Overlay checked-in YAML with runtime environment values."""
    overrides: Dict[str, Any] = {}

    env_paths = {
        "OPENAI_API_KEY": ("llm", "api_key"),
        "CONTEXT_ENGINE_MODEL": ("llm", "model"),
        "FAST_LLM_MODEL": ("llm", "roles", "fast", "model"),
        "STRONG_LLM_MODEL": ("llm", "roles", "strong", "model"),
        "REFINEMENT_LLM_MODEL": ("llm", "roles", "refinement", "model"),
        "SUMMARIZATION_LLM_MODEL": ("llm", "roles", "summarization", "model"),
        "LLM_PROVIDER": ("llm", "provider"),
        "FAST_LLM_PROVIDER": ("llm", "roles", "fast", "provider"),
        "STRONG_LLM_PROVIDER": ("llm", "roles", "strong", "provider"),
        "REFINEMENT_LLM_PROVIDER": ("llm", "roles", "refinement", "provider"),
        "SUMMARIZATION_LLM_PROVIDER": ("llm", "roles", "summarization", "provider"),
        "BEDROCK_MODEL_ID": ("llm", "bedrock_model_id"),
        "FAST_BEDROCK_MODEL_ID": ("llm", "roles", "fast", "bedrock_model_id"),
        "STRONG_BEDROCK_MODEL_ID": ("llm", "roles", "strong", "bedrock_model_id"),
        "REFINEMENT_BEDROCK_MODEL_ID": ("llm", "roles", "refinement", "bedrock_model_id"),
        "SUMMARIZATION_BEDROCK_MODEL_ID": ("llm", "roles", "summarization", "bedrock_model_id"),
        "BEDROCK_REGION": ("llm", "bedrock_region"),
        "FAST_BEDROCK_REGION": ("llm", "roles", "fast", "bedrock_region"),
        "STRONG_BEDROCK_REGION": ("llm", "roles", "strong", "bedrock_region"),
        "REFINEMENT_BEDROCK_REGION": ("llm", "roles", "refinement", "bedrock_region"),
        "SUMMARIZATION_BEDROCK_REGION": ("llm", "roles", "summarization", "bedrock_region"),
        "MONGODB_URI": ("mongo", "uri"),
        "BUSINESS_SERVICE_URL": ("business_service", "url"),
        "INTERNAL_SERVICE_API_KEY": ("business_service", "internal_service_api_key"),
        "MCP_SERVER_URL": ("mcp", "servers", "default", "url"),
        "MCP_TRANSPORT": ("mcp", "servers", "default", "transport"),
        "CE_SEMANTIC_GROUNDING_MODE": ("semantic_grounding", "mode"),
        "CE_POST_TURN_LEARNING_MODE": ("post_turn_learning", "mode"),
    }
    for env_name, path in env_paths.items():
        _copy_env(overrides, env_name, path)

    bool_env_paths = {
        "CE_ADMISSION_CONTROL_ENABLED": ("admission_control", "enabled"),
        "CE_SESSION_SEMANTIC_CACHE_ENABLED": ("caching", "session_cache", "enabled"),
        "CE_SESSION_SEMANTIC_CACHE_REQUIRE_POLICY_OPT_IN": (
            "caching",
            "session_cache",
            "require_policy_opt_in",
        ),
        "CE_OPTIONAL_EVIDENCE_LLM_ENABLED": (
            "mcp",
            "evidence_planning",
            "optional_llm_enabled",
        ),
        "CE_SEMANTIC_GROUNDING_ENABLED": ("semantic_grounding", "enabled"),
        "CE_SEMANTIC_GROUNDING_REQUIRE_POLICY_OPT_IN": (
            "semantic_grounding",
            "require_policy_opt_in",
        ),
        "CE_POST_TURN_LEARNING_ENABLED": ("post_turn_learning", "enabled"),
    }
    for env_name, path in bool_env_paths.items():
        _copy_bool_env(overrides, env_name, path)

    int_env_paths = {
        "CE_MAX_CONCURRENT_REQUESTS": ("admission_control", "max_concurrent_requests"),
        "CE_ADMISSION_RETRY_AFTER_SECONDS": ("admission_control", "retry_after_seconds"),
        "CE_SEMANTIC_GROUNDING_MAX_EVIDENCE_CHARS": (
            "semantic_grounding",
            "max_evidence_chars",
        ),
        "CE_SEMANTIC_GROUNDING_MAX_ANSWER_CHARS": (
            "semantic_grounding",
            "max_answer_chars",
        ),
        "CE_SEMANTIC_GROUNDING_MAX_UNSUPPORTED_CLAIMS": (
            "semantic_grounding",
            "max_unsupported_claims",
        ),
        "CE_POST_TURN_LEARNING_MAX_INPUT_CHARS": (
            "post_turn_learning",
            "max_input_chars",
        ),
        "CE_POST_TURN_LEARNING_MAX_CANDIDATES": (
            "post_turn_learning",
            "max_candidates",
        ),
    }
    for env_name, path in int_env_paths.items():
        _copy_int_env(overrides, env_name, path)

    float_env_paths = {
        "CE_SEMANTIC_GROUNDING_TIMEOUT_SECONDS": (
            "semantic_grounding",
            "timeout_seconds",
        ),
        "CE_POST_TURN_LEARNING_TIMEOUT_SECONDS": (
            "post_turn_learning",
            "timeout_seconds",
        ),
    }
    for env_name, path in float_env_paths.items():
        _copy_float_env(overrides, env_name, path)

    if os.getenv("MONGODB_DATABASE"):
        _set_nested(
            overrides,
            ("mongo", "db_name"),
            _validate_context_engine_mongo_database(os.getenv("MONGODB_DATABASE")),
        )

    return overrides
