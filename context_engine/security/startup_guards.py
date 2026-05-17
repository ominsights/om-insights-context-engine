"""Startup-time security guards for Context Engine."""

from shared_layer.utils import is_local_environment


def enforce_startup_security(*, environment: str, ce_api_key: str) -> None:
    """Fail startup before serving an unauthenticated CE in deployed environments."""
    if is_local_environment(environment):
        return
    if not str(ce_api_key or "").strip():
        raise RuntimeError("CE_API_KEY is required when ENVIRONMENT is not local/development/test")
