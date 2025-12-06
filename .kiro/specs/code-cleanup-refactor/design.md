# Design Document: Code Cleanup and Project Structure Refactor

## Overview

This design document outlines the systematic refactoring of the OmInsights Context Engine to improve code organization, maintainability, and adherence to design principles. The refactor focuses on:

1. **Separation of Concerns**: Clear boundaries between HTTP handling, business logic, and external service communication
2. **Consistent Naming**: Standardized naming conventions across classes, methods, and variables
3. **Dependency Injection**: Proper container initialization and lifecycle management
4. **Architectural Clarity**: Well-defined layers with explicit responsibilities
5. **Code Quality**: Elimination of duplication, unused code, and improved documentation
6. **Error Handling**: Comprehensive error handling with proper logging and trace propagation
7. **Type Safety**: Complete type hints and validation throughout the codebase

The refactor maintains all existing functionality while improving internal structure and maintainability.

## Architecture

### Current State Analysis

The application follows a layered architecture:
- **HTTP Layer** (`app.py`): FastAPI application and route handlers
- **Handler Layer** (`handler.py`): Request entry point
- **Service Layer** (`ContextEngineService`): Business logic orchestration
- **Client Layer** (`MCPClient`): External service communication
- **Memory Layer**: Session and business memory management
- **Adapter Layer**: AWS and MongoDB integrations

### Proposed Improvements

1. **Handler Layer Refinement**
   - Remove HTTP-specific logic from handler
   - Ensure handler only translates HTTP requests to domain models
   - Implement proper exception translation to HTTP responses

2. **Service Layer Enhancement**
   - Ensure service layer has no FastAPI dependencies
   - Improve method organization and clarity
   - Add comprehensive logging with trace context

3. **DI Container Optimization**
   - Initialize container once at application startup
   - Reuse container across requests
   - Ensure all providers are properly typed and documented

4. **Configuration Management**
   - Centralize configuration loading
   - Implement type-safe configuration access
   - Add validation for required configuration

5. **Error Handling Strategy**
   - Define domain-specific exceptions
   - Implement exception translation in handler
   - Ensure all errors are logged with context

## Components and Interfaces

### HTTP Layer (`app.py`)

**Responsibilities:**
- Define FastAPI routes and middleware
- Handle HTTP request/response translation
- Manage application lifecycle

**Key Changes:**
- Add proper exception handlers for domain exceptions
- Implement structured logging middleware
- Add request/response validation

### Handler Layer (`handler.py`)

**Responsibilities:**
- Translate HTTP requests to domain models
- Delegate to service layer
- Translate domain exceptions to HTTP responses

**Key Changes:**
- Remove HTTP context from service calls
- Implement proper exception handling
- Add trace ID propagation

### Service Layer (`ContextEngineService`)

**Responsibilities:**
- Orchestrate business logic
- Coordinate between components
- Manage request lifecycle

**Key Changes:**
- Remove unused parameters (e.g., `agent_factory`)
- Improve method organization
- Add comprehensive logging
- Ensure no FastAPI dependencies

### DI Container (`ContextEngineContainer`)

**Responsibilities:**
- Manage service lifecycle
- Wire dependencies
- Provide configuration

**Key Changes:**
- Initialize as singleton at startup
- Ensure proper provider typing
- Add documentation for all providers

### Configuration Management

**Current State:**
- YAML-based configuration
- Environment variable overrides
- Loaded via `dependency-injector` providers

**Improvements:**
- Add configuration validation
- Implement type-safe access
- Add default values for optional settings
- Fail fast on missing required configuration

## Data Models

### Request Model (`models/request.py`)

**Current Structure:**
```python
class Request:
    business_id: str
    session_id: str
    conversation_id: str
    query: str
    debug: bool
```

**Improvements:**
- Add comprehensive docstrings
- Add field validation
- Add default values where appropriate

### Response Model (`models/mcp_response.py`)

**Current Structure:**
```python
class MCPResponse:
    success: bool
    data: dict
    error: Optional[str]
```

**Improvements:**
- Add comprehensive docstrings
- Add field validation
- Ensure consistent response structure

### MCPContext Model (`models/mcp_context.py`)

**Current Structure:**
- Holds request context
- Manages resources
- Tracks conversation state

**Improvements:**
- Add comprehensive docstrings
- Ensure all fields are properly typed
- Add validation for required fields

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Request Isolation

*For any* two concurrent requests with different session IDs, the service layer SHALL process them independently without cross-contamination of session memory or context.

**Validates: Requirements 1.1, 1.2**

### Property 2: Exception Translation

*For any* domain exception raised in the service layer, the handler SHALL translate it to an appropriate HTTP response without losing error context or trace information.

**Validates: Requirements 1.3, 6.2**

### Property 3: Trace Propagation

*For any* request processed through the application, the trace ID SHALL be present in all log messages and responses throughout the entire request lifecycle.

**Validates: Requirements 6.3, 6.4**

### Property 4: Configuration Consistency

*For any* configuration key accessed through the DI container, the value SHALL be consistent throughout the request lifecycle and match the configured source (YAML or environment variable).

**Validates: Requirements 10.1, 10.2**

### Property 5: Dependency Injection Singleton

*For any* service registered as a singleton in the DI container, multiple requests SHALL receive the same instance without requiring re-initialization.

**Validates: Requirements 3.1, 3.2**

### Property 6: Type Safety

*For any* function with type hints, the actual parameters passed SHALL match the declared types, and the return value SHALL match the declared return type.

**Validates: Requirements 8.1, 8.2**

### Property 7: Model Validation

*For any* Request model instantiated with invalid data, the model SHALL raise a validation error before being passed to the service layer.

**Validates: Requirements 9.1, 9.4**

### Property 8: No Unused Dependencies

*For any* service class, all constructor parameters SHALL be used within the class methods, with no unused injected dependencies.

**Validates: Requirements 5.3**

## Error Handling

### Error Categories

1. **Validation Errors**: Invalid request data
   - HTTP Status: 400 Bad Request
   - Example: Missing required field in Request model

2. **Configuration Errors**: Missing or invalid configuration
   - HTTP Status: 500 Internal Server Error
   - Example: Missing MongoDB URI

3. **Service Errors**: Business logic failures
   - HTTP Status: 500 Internal Server Error
   - Example: MCP tool execution failure

4. **External Service Errors**: AWS, MongoDB, or MCP failures
   - HTTP Status: 503 Service Unavailable
   - Example: MongoDB connection timeout

### Error Handling Strategy

1. **Service Layer**: Raise domain-specific exceptions with context
2. **Handler Layer**: Catch exceptions and translate to HTTP responses
3. **HTTP Layer**: Return appropriate HTTP status codes and error messages
4. **Logging**: Log all errors with trace ID and context

### Exception Hierarchy

```
Exception
├── ValidationError (400)
├── ConfigurationError (500)
├── ServiceError (500)
│   ├── MCPExecutionError
│   ├── MemoryError
│   └── PromptBuildingError
└── ExternalServiceError (503)
    ├── MongoDBError
    ├── RedisError
    └── BedrockError
```

## Testing Strategy

### Unit Testing

Unit tests verify specific examples and edge cases:

1. **Request Model Validation**
   - Valid requests are accepted
   - Invalid requests raise validation errors
   - Required fields are enforced

2. **Response Model Construction**
   - Responses include all required fields
   - Response structure is consistent

3. **Handler Exception Translation**
   - Domain exceptions are translated to HTTP responses
   - Error messages are preserved
   - Trace IDs are included in responses

4. **Service Layer Logic**
   - Memory coordination works correctly
   - Tool execution is orchestrated properly
   - LLM invocation receives correct context

5. **Configuration Loading**
   - YAML configuration is loaded correctly
   - Environment variables override YAML values
   - Missing required configuration fails fast

### Property-Based Testing

Property-based tests verify universal properties across all inputs:

1. **Request Isolation Property** (Property 1)
   - Generate multiple concurrent requests with different session IDs
   - Verify no cross-contamination of session memory

2. **Exception Translation Property** (Property 2)
   - Generate various domain exceptions
   - Verify handler translates them to HTTP responses

3. **Trace Propagation Property** (Property 3)
   - Generate requests with trace IDs
   - Verify trace IDs appear in all log messages

4. **Configuration Consistency Property** (Property 4)
   - Generate various configuration values
   - Verify consistency throughout request lifecycle

5. **Singleton Property** (Property 5)
   - Generate multiple requests
   - Verify singleton services return same instance

6. **Type Safety Property* (Property 6)
   - Generate various input types
   - Verify type hints are enforced

7. **Model Validation Property* (Property 7)
   - Generate invalid request data
   - Verify validation errors are raised

8. **No Unused Dependencies Property* (Property 8)
   - Analyze service classes
   - Verify all constructor parameters are used

### Testing Framework

- **Unit Tests**: pytest with pytest-asyncio for async support
- **Property-Based Tests**: hypothesis for Python property-based testing
- **Minimum Iterations**: 100 iterations per property test
- **Coverage Target**: >80% code coverage

### Test Organization

- Unit tests co-located with source files using `.test.py` suffix
- Property tests in dedicated test files
- Test fixtures for common setup
- Mock external services (MongoDB, Redis, Bedrock) for unit tests
- Integration tests for end-to-end flows

## Implementation Approach

### Phase 1: Foundation
1. Define domain-specific exceptions
2. Refactor handler layer to remove HTTP logic
3. Update service layer to remove unused dependencies
4. Initialize DI container at startup

### Phase 2: Cleanup
1. Remove unused imports and code
2. Standardize naming conventions
3. Add type hints throughout
4. Add comprehensive docstrings

### Phase 3: Enhancement
1. Improve error handling and logging
2. Add configuration validation
3. Enhance request/response models
4. Implement proper exception translation

### Phase 4: Testing
1. Write unit tests for all components
2. Write property-based tests for correctness properties
3. Achieve >80% code coverage
4. Verify all properties hold

### Phase 5: Integration
1. Verify all tests pass
2. Perform integration testing
3. Update documentation
4. Deploy and monitor

## Success Criteria

1. All requirements are met
2. All correctness properties hold
3. Code coverage >80%
4. All tests pass
5. No breaking changes to API
6. Improved code maintainability and readability
7. Clear architectural boundaries
8. Comprehensive error handling
