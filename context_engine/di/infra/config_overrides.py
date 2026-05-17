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
        "BUSINESS_SERVICE_URL": ("kb", "business_service_url"),
        "INTERNAL_SERVICE_API_KEY": ("kb", "internal_service_api_key"),
        "MCP_SERVER_URL": ("mcp", "servers", "default", "url"),
        "MCP_TRANSPORT": ("mcp", "servers", "default", "transport"),
    }
    for env_name, path in env_paths.items():
        _copy_env(overrides, env_name, path)

    if os.getenv("MONGODB_DATABASE"):
        _set_nested(
            overrides,
            ("mongo", "db_name"),
            _validate_context_engine_mongo_database(os.getenv("MONGODB_DATABASE")),
        )

    return overrides
