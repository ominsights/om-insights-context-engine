"""Domain-specific exceptions for the Context Engine."""

from .base import ContextEngineException
from .validation import ValidationError
from .configuration import ConfigurationError
from .service import (
    ServiceError,
    MCPExecutionError,
    MemoryError,
    PromptBuildingError,
)
from .external import (
    ExternalServiceError,
    MongoDBError,
    RedisError,
    BedrockError,
)

__all__ = [
    "ContextEngineException",
    "ValidationError",
    "ConfigurationError",
    "ServiceError",
    "MCPExecutionError",
    "MemoryError",
    "PromptBuildingError",
    "ExternalServiceError",
    "MongoDBError",
    "RedisError",
    "BedrockError",
]
