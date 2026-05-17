"""Config value helpers shared by DI provider factories."""

from typing import Any

from dependency_injector import containers


def get_config_value(config: Any, path: str, default: Any = None) -> Any:
    """Resolve nested config values from a DI Configuration, container, or plain dict."""
    source = getattr(config, "config", config)

    if isinstance(source, dict):
        value = source
        for part in path.split("."):
            if not isinstance(value, dict):
                return default
            value = value.get(part)
            if value is None:
                return default
        return value

    accessor = source
    for part in path.split("."):
        try:
            accessor = getattr(accessor, part)
        except Exception:
            return default

    try:
        value = accessor()
        return value if value is not None else default
    except Exception:
        return default


def get_container_config_value(
    container: containers.DeclarativeContainer,
    key_path: str,
    default: Any = None,
) -> Any:
    """Backward-compatible container-first config lookup."""
    return get_config_value(container, key_path, default)


def as_bool(value: Any, default: bool = True) -> bool:
    """Coerce YAML/env style boolean values for provider factories."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)
