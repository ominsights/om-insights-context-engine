"""Core infrastructure configuration validation."""

from dependency_injector import containers

from context_engine.config.validator import ConfigValidator
from context_engine.di.infra.deployment_guards import _validate_context_engine_mongo_database
from context_engine.exceptions.configuration import ConfigurationError
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine")


def validate_core_configuration(container: containers.DeclarativeContainer) -> None:
    """Validate core infrastructure configuration."""
    try:
        llm_config = container.config.llm()
        mongo_db_name = _validate_context_engine_mongo_database(container.config.mongo.db_name())
        config_dict = {
            "mongo": {
                "uri": container.config.mongo.uri(),
                "db_name": mongo_db_name,
                "session_checkpoint_collection_name": container.config.mongo.session_checkpoint_collection_name(),
            },
            "llm": llm_config,
            "session_memory": {
                "use_inmemory_store": container.config.session_memory.use_inmemory_store(),
                "ttl_seconds": container.config.session_memory.get("ttl_seconds", 86400),
                "max_messages": container.config.session_memory.get("max_messages", 50),
            },
        }
    except Exception as exc:
        raise ConfigurationError(
            f"Failed to extract configuration for validation: {str(exc)}",
            details={"error": str(exc)},
        ) from exc

    core_required_keys = ["mongo.uri", "mongo.db_name", "mongo.session_checkpoint_collection_name", "llm.model"]
    llm_provider = (config_dict.get("llm", {}).get("provider") or "openai").lower()
    if llm_provider == "openai":
        core_required_keys.append("llm.api_key")
    fast_provider = (
        config_dict.get("llm", {}).get("roles", {}).get("fast", {}).get("provider")
        or llm_provider
    ).lower()
    if fast_provider == "openai" and "llm.api_key" not in core_required_keys:
        core_required_keys.append("llm.api_key")

    missing_keys = []
    for key_path in core_required_keys:
        value = ConfigValidator._get_nested_value(config_dict, key_path)
        if value is None or (isinstance(value, str) and not value.strip()):
            missing_keys.append(key_path)

    if missing_keys:
        raise ConfigurationError(
            f"Missing required core configuration keys: {', '.join(missing_keys)}",
            details={"missing_keys": missing_keys},
        )

    logger.info("Core infrastructure configuration validated successfully")
