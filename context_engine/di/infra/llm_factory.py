"""Role-based LLM provider factory for Context Engine infrastructure."""

import os
from typing import Any

from context_engine.config.settings import LLMSettings
from context_engine.di.infra.config_values import get_config_value
from context_engine.exceptions.configuration import ConfigurationError
from context_engine.llm.local_deterministic import LocalDeterministicChatModel
from context_engine.llm.token_aware_openai import TokenAwareChatOpenAI
from shared_layer.logging import StructuredLogger
from shared_layer.utils import allow_local_provider_override, is_local_environment

logger = StructuredLogger.get_logger("context-engine")


def _get_role_config_value(config: Any, role: str, key: str, default: Any = None) -> Any:
    """Resolve `llm.roles.<role>.<key>` with fallback to legacy `llm.<key>`."""
    if isinstance(config, LLMSettings):
        return config.role_value(role, key, default)
    role_path = f"llm.roles.{role}.{key}" if role else None
    if role_path:
        role_value = get_config_value(config, role_path, None)
        if role_value is not None and not (isinstance(role_value, str) and not role_value.strip()):
            return role_value
    return get_config_value(config, f"llm.{key}", default)


def _create_llm_from_config(config: Any, role: str = "synthesis"):
    """Create an LLM instance for a named role."""
    provider = os.getenv("LLM_PROVIDER") or _get_role_config_value(config, role, "provider", "openai") or "openai"
    provider = str(provider).lower().strip()

    if provider == "bedrock":
        try:
            from langchain_aws import ChatBedrock
        except ImportError as exc:
            raise ImportError(
                "langchain_aws is required for Bedrock LLM provider. "
                "Install via: pip install langchain-aws"
            ) from exc
        model_id = _get_role_config_value(config, role, "bedrock_model_id", "anthropic.claude-3-sonnet-20240229-v1:0")
        region = _get_role_config_value(config, role, "bedrock_region") or os.getenv("AWS_REGION", "ap-south-1")
        temperature = float(_get_role_config_value(config, role, "temperature", 0.1) or 0.1)
        logger.info("Using ChatBedrock LLM", role=role, model_id=model_id, region=region)
        return ChatBedrock(
            model_id=model_id,
            region_name=region,
            model_kwargs={"temperature": temperature},
        )

    if provider == "local":
        environment = os.getenv("ENVIRONMENT", "local")
        if not is_local_environment(environment) and not allow_local_provider_override():
            raise ConfigurationError(
                "LLM_PROVIDER=local is only allowed in local/dev/test environments",
                details={"provider": provider, "environment": environment, "role": role},
            )
        logger.info("Using LocalDeterministicChatModel LLM", role=role)
        return LocalDeterministicChatModel(role=role)

    model = os.getenv("CONTEXT_ENGINE_MODEL") or _get_role_config_value(config, role, "model", "gpt-4.1")
    temperature = float(_get_role_config_value(config, role, "temperature", 0.1) or 0.1)
    api_key = getattr(config, "api_key", None) if isinstance(config, LLMSettings) else get_config_value(config, "llm.api_key", "")
    api_key = api_key or os.getenv("OPENAI_API_KEY", "")
    logger.info("Using TokenAwareChatOpenAI LLM", role=role, model=model)
    return TokenAwareChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=api_key,
    )
