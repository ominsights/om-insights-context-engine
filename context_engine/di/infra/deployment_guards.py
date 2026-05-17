"""Deployment-safety guards for Context Engine infrastructure wiring."""

import os
from typing import Any

from context_engine.exceptions.configuration import ConfigurationError

_CONTEXT_ENGINE_DATABASE_NAME = "context-engine"
_DEFAULT_BUSINESS_DATABASE_NAME = "business-service"


def _allow_cross_service_mongo_database_override() -> bool:
    value = os.getenv("ALLOW_CROSS_SERVICE_MONGO_DATABASE_FOR_TESTS", "")
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _validate_context_engine_mongo_database(db_name: Any) -> str:
    """Reject Business Service as the Context Engine MongoDB target."""
    normalized = str(db_name or "").strip()
    business_db = str(os.getenv("BUSINESS_DATABASE", _DEFAULT_BUSINESS_DATABASE_NAME) or "").strip()
    blocked_names = {_DEFAULT_BUSINESS_DATABASE_NAME}
    if business_db:
        blocked_names.add(business_db)

    if normalized in blocked_names and not _allow_cross_service_mongo_database_override():
        raise ConfigurationError(
            "Context Engine MongoDB database must not point at the Business Service database",
            config_key="mongo.db_name",
            details={
                "configured_database": normalized,
                "expected_database": _CONTEXT_ENGINE_DATABASE_NAME,
                "override": "ALLOW_CROSS_SERVICE_MONGO_DATABASE_FOR_TESTS",
            },
        )
    return normalized
