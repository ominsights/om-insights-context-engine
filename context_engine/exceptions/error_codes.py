"""Context Engine error-code mappings for shared exception handling."""

from typing import Dict, Tuple, Type

from context_engine.exceptions.base import ContextEngineException
from context_engine.exceptions.configuration import ConfigurationError
from context_engine.exceptions.external import BedrockError, ExternalServiceError, MongoDBError, RedisError
from context_engine.exceptions.service import (
    LLMInvocationError,
    MCPExecutionError,
    MemoryError,
    PromptBuildingError,
    ServiceError,
)
from context_engine.exceptions.validation import ValidationError
from shared_layer.exceptions import ErrorCodeRegistry

_ERROR_CODE_MAPPINGS: Dict[Type[Exception], Tuple[str, int]] = {
    ContextEngineException: ("CE-GEN-001", 500),
    ValidationError: ("CE-VAL-001", 400),
    ConfigurationError: ("CE-CFG-001", 500),
    ServiceError: ("CE-SVC-001", 500),
    MCPExecutionError: ("CE-SVC-002", 500),
    MemoryError: ("CE-SVC-003", 500),
    PromptBuildingError: ("CE-SVC-004", 500),
    LLMInvocationError: ("CE-EXT-005", 503),
    ExternalServiceError: ("CE-EXT-001", 503),
    MongoDBError: ("CE-EXT-002", 503),
    RedisError: ("CE-EXT-003", 503),
    BedrockError: ("CE-EXT-004", 503),
}


def register_context_engine_error_codes() -> None:
    """Register CE exception-to-error-code mappings with the shared registry."""
    ErrorCodeRegistry.register_batch(_ERROR_CODE_MAPPINGS)
