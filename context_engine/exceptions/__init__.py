"""Domain-specific exceptions for the Context Engine."""

from .base import ContextEngineException
from .configuration import ConfigurationError
from .external import (ExternalServiceError, MongoDBError, RedisError, BedrockError, )
from .registration import (CE_ERROR_CODES, register_context_engine_errors, get_context_engine_error_codes, )
from .service import (ServiceError, MCPExecutionError, MemoryError, PromptBuildingError, LLMInvocationError,
					  ContextLoadingError, )
from .validation import ValidationError

__all__=[  # Base exception
	"ContextEngineException",  # Validation
	"ValidationError",  # Configuration
	"ConfigurationError",  # Service layer
	"ServiceError", "MCPExecutionError", "MemoryError", "PromptBuildingError", "LLMInvocationError",
	"ContextLoadingError",  # External services
	"ExternalServiceError", "MongoDBError", "RedisError", "BedrockError",  # Registration
	"CE_ERROR_CODES", "register_context_engine_errors", "get_context_engine_error_codes", ]