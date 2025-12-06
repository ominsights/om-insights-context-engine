# Implementation Plan: Code Cleanup and Project Structure Refactor

## Phase 1: Foundation and Exception Handling

- [x] 1. Define domain-specific exceptions
  - Create `context_engine/exceptions/` directory
  - Define base `ContextEngineException` class
  - Define specific exception types: `ValidationError`, `ConfigurationError`, `ServiceError`, `MCPExecutionError`, `MemoryError`, `PromptBuildingError`, `ExternalServiceError`, `MongoDBError`, `RedisError`, `BedrockError`
  - Add proper exception hierarchy with meaningful error messages
  - _Requirements: 6.1, 6.2_

- [ ]* 1.1 Write unit tests for exception hierarchy
  - Test exception instantiation with messages
  - Test exception inheritance chain
  - _Requirements: 6.1, 6.2_

- [x] 2. Update FastAPI application to use exception handlers
  - Add exception handlers for each domain exception type in `app.py`
  - Implement proper HTTP status code mapping
  - Add structured error response format
  - Ensure trace IDs are included in error responses
  - Update handler to raise domain exceptions instead of generic exceptions
  - _Requirements: 1.3, 6.2_

- [ ]* 2.1 Write unit tests for FastAPI exception handlers
  - Test exception handler registration
  - Test HTTP status code mapping
  - Test error response structure
  - Test trace ID propagation in responses
  - _Requirements: 1.3, 6.2_

- [x] 3. Initialize DI container at application startup
  - Create `context_engine/di/container_manager.py` for container lifecycle management
  - Initialize container as singleton in `app.py` startup event
  - Update `handler.py` to accept container as parameter instead of creating new instances
  - Add container reuse verification
  - _Requirements: 1.4, 3.1, 3.2_

- [ ]* 3.1 Write property test for DI container singleton
  - **Feature: code-cleanup-refactor, Property 5: Dependency Injection Singleton**
  - Generate multiple requests
  - Verify singleton services return same instance
  - **Validates: Requirements 3.1, 3.2**

## Phase 2: Service Layer Cleanup

- [-] 4. Remove unused dependencies from ContextEngineService
  - Remove unused `agent_factory` parameter from constructor
  - Remove unused `bedrock_repository` parameter from constructor
  - Update `context_engine_container.py` to not inject these dependencies
  - Verify service still functions correctly
  - _Requirements: 5.2, 5.3_

- [ ]* 4.1 Write unit tests for ContextEngineService
  - Test service initialization with required dependencies only
  - Test request processing flow
  - Test memory coordination
  - _Requirements: 1.2_

- [x] 5. Add comprehensive logging to service layer
  - Add trace ID parameter to `process_request` method
  - Add trace ID, session ID, and business ID to all log messages in service
  - Log key decision points: memory loading, tool execution, LLM invocation, memory persistence
  - Use structured logging format with context
  - _Requirements: 6.1, 6.3, 6.4_

- [ ]* 5.1 Write property test for trace propagation
  - **Feature: code-cleanup-refactor, Property 3: Trace Propagation**
  - Generate requests with trace IDs
  - Verify trace IDs appear in all log messages
  - **Validates: Requirements 6.3, 6.4**

- [x] 6. Verify service layer has no FastAPI dependencies
  - Audit all imports in `context_engine/service/` directory
  - Audit all imports in `context_engine/memory/` directory
  - Audit all imports in `context_engine/fusion/` directory
  - Remove any FastAPI, Starlette, or HTTP-related imports if found
  - _Requirements: 1.2_

- [ ]* 6.1 Write property test for request isolation
  - **Feature: code-cleanup-refactor, Property 1: Request Isolation**
  - Generate multiple concurrent requests with different session IDs
  - Verify no cross-contamination of session memory
  - **Validates: Requirements 1.1, 1.2**

## Phase 3: Code Cleanup and Naming

- [x] 7. Remove unused imports throughout codebase
  - Remove unused `json` import from `handler.py`
  - Scan and remove unused imports from all modules in `context_engine/`
  - Verify no import errors after cleanup by running tests
  - _Requirements: 5.1_

- [x] 8. Remove commented-out code
  - Remove commented-out code in `resource_loader.py` (lines 55-71)
  - Remove commented-out code in `service/context_engine_service.py` (line 46)
  - Scan for other commented-out code blocks and remove or document with clear TODO
  - Verify no functionality is lost
  - _Requirements: 5.4_

- [x] 9. Standardize naming conventions
  - Verify all service classes follow `<Domain>Service` pattern (already compliant)
  - Review and rename any unclear method names in service layer
  - Review and rename any unclear variable names to use snake_case
  - Update all references to renamed items
  - _Requirements: 2.1, 2.2, 2.3_

- [ ]* 9.1 Write property test for naming conventions
  - **Feature: code-cleanup-refactor, Property 2: Naming Conventions**
  - Inspect class names for `<Domain>Service` pattern
  - Inspect method names for clarity
  - Inspect variable names for snake_case
  - **Validates: Requirements 2.1, 2.2, 2.3**

- [ ]* 9.2 Write property test for no unused dependencies
  - **Feature: code-cleanup-refactor, Property 8: No Unused Dependencies**
  - Analyze service classes
  - Verify all constructor parameters are used
  - **Validates: Requirements 5.3**

## Phase 4: Type Hints and Documentation

- [x] 10. Add type hints to functions missing them
  - Add type hints to functions in `context_engine/agents/` directory
  - Add type hints to functions in `context_engine/memory/` directory
  - Add type hints to functions in `context_engine/fusion/` directory
  - Add type hints to functions in `context_engine/resources/` directory
  - Use proper type annotations from `typing` module
  - _Requirements: 8.1, 8.2_

- [ ]* 10.1 Write property test for type safety
  - **Feature: code-cleanup-refactor, Property 6: Type Safety**
  - Generate various input types
  - Verify type hints are enforced
  - **Validates: Requirements 8.1, 8.2**

- [x] 11. Add comprehensive docstrings
  - Add docstrings to all public methods in `ContextEngineService`
  - Add docstrings to all public methods in `MCPClient`
  - Add docstrings to all public methods in `MemoryCoordinator`
  - Add docstrings to all public methods in `PromptBuilder`
  - Explain purpose, parameters, and return values using Google or NumPy style
  - _Requirements: 8.3_

- [x] 12. Add inline comments for complex logic
  - Add comments to complex logic in `MemoryCoordinator`
  - Add comments to complex logic in `PromptBuilder.synthesize`
  - Add comments to complex logic in `MCPClient._run_tools_async`
  - Ensure comments explain "why" not "what"
  - _Requirements: 8.4_

- [x] 13. Enhance request and response models with docstrings
  - Add comprehensive class docstring to `Request` model
  - Add field descriptions to `Request` model fields
  - Add comprehensive class docstring to `MCPResponse` model
  - Add field descriptions to `MCPResponse` model fields
  - Add comprehensive class docstring to `MCPContext` model
  - _Requirements: 9.1, 9.2, 9.3_

- [ ]* 13.1 Write property test for model validation
  - **Feature: code-cleanup-refactor, Property 7: Model Validation**
  - Generate invalid request data (missing required fields, invalid types)
  - Verify validation errors are raised by Pydantic
  - **Validates: Requirements 9.1, 9.4**

## Phase 5: Configuration and Integration

- [x] 14. Improve configuration management
  - Add configuration validation at container initialization
  - Add type-safe configuration access methods in container
  - Add default values for optional settings in YAML
  - Add fail-fast checks for missing required configuration (MongoDB URI, MCP servers)
  - _Requirements: 10.1, 10.2, 10.3_

- [ ]* 14.1 Write property test for configuration consistency
  - **Feature: code-cleanup-refactor, Property 4: Configuration Consistency**
  - Generate various configuration values
  - Verify consistency throughout request lifecycle
  - **Validates: Requirements 10.1, 10.2**

- [x] 15. Verify MCP client container integration
  - Verify MCP container receives configuration from main container correctly
  - Verify no circular dependencies between containers
  - Verify MCP client is singleton (check container provider)
  - Add integration test for configuration propagation
  - _Requirements: 7.1, 7.2, 7.3, 7.4_

- [ ]* 15.1 Write unit tests for MCP container integration
  - Test MCP container initialization
  - Test configuration propagation from main container
  - Test singleton behavior of MCP client
  - _Requirements: 7.1, 7.2, 7.3_

- [x] 16. Verify architectural layer separation
  - Audit `handler.py` - should only handle HTTP translation
  - Audit `context_engine_service.py` - should only orchestrate business logic
  - Audit `mcp/client.py` - should only handle MCP communication
  - Audit adapters in `shared_layer/` - should only abstract external services
  - Document any violations and create follow-up tasks if needed
  - _Requirements: 4.1, 4.2, 4.3, 4.4_

- [ ]* 16.1 Write property test for exception translation
  - **Feature: code-cleanup-refactor, Property 2: Exception Translation**
  - Generate various domain exceptions
  - Verify handler translates them to HTTP responses with correct status codes
  - **Validates: Requirements 1.3, 6.2**

## Phase 6: Testing and Validation

- [x] 17. Checkpoint - Ensure all tests pass
  - Run all unit tests with `pytest`
  - Run all property-based tests
  - Fix any failing tests
  - Verify code coverage >80% with `pytest --cov=context_engine`
  - _Requirements: All_

- [ ]* 17.1 Generate code coverage report
  - Run pytest with coverage: `pytest --cov=context_engine --cov-report=html`
  - Review HTML coverage report
  - Identify any critical uncovered code paths
  - _Requirements: All_

- [x] 18. Perform integration testing
  - Run existing integration test `test_mcp_integration.py`
  - Add integration test for error handling across layers
  - Add integration test for configuration loading
  - Verify memory coordination works end-to-end
  - _Requirements: All_

- [ ]* 18.1 Write additional integration tests
  - Test complete request/response cycle with various inputs
  - Test error scenarios (invalid requests, service failures)
  - Test configuration scenarios (missing config, invalid config)
  - _Requirements: All_

- [x] 19. Final verification
  - Verify all requirements are met by reviewing requirements document
  - Verify all correctness properties hold by running property tests
  - Verify no breaking changes to API by checking endpoint signatures
  - Verify code quality improvements (no unused code, proper naming, type hints)
  - _Requirements: All_

- [x] 20. Final Checkpoint - Ensure all tests pass
  - Run full test suite one final time
  - Ensure all tests pass, ask the user if questions arise
