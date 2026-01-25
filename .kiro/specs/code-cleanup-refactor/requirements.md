# Requirements Document: Code Cleanup and Project Structure Refactor

## Introduction

The OmInsights Context Engine is a FastAPI-based MCP client service that manages conversation context, session memory, and LLM integration. This feature aims to improve code organization, maintainability, and adherence to design principles through systematic cleanup and structural improvements. The refactor will enhance separation of concerns, reduce code duplication, improve naming conventions, and establish clearer architectural boundaries without changing core functionality.

## Glossary

- **Context Engine**: The main service orchestrating MCP tool execution, memory management, and LLM integration
- **MCP Client**: Model Context Protocol client responsible for tool loading and execution
- **Session Memory**: Short-term conversation history storage (Redis or in-memory)
- **Business Memory**: Long-term summaries stored in MongoDB
- **DI Container**: Dependency Injection container managing service lifecycle and dependencies
- **Handler**: Entry point for incoming requests that delegates to the service layer
- **Prompt Builder**: Component responsible for assembling LLM prompts from context and tool results
- **Memory Coordinator**: Orchestrator managing session and business memory lifecycle
- **Resource Loader**: Component for loading static resources and context data
- **Tool Stage**: Result of MCP tool execution containing selection messages and tool results

## Requirements

### Requirement 1

**User Story:** As a developer, I want clear separation between HTTP concerns and business logic, so that the application is easier to test and maintain.

#### Acceptance Criteria

1. WHEN the FastAPI application receives a request THEN the handler SHALL delegate to the service layer without HTTP-specific logic
2. WHEN the service layer processes a request THEN it SHALL not depend on FastAPI Request objects or HTTP context
3. WHEN the handler catches exceptions THEN the service layer SHALL raise domain-specific exceptions that the handler translates to HTTP responses
4. WHEN the application starts THEN the DI container SHALL be initialized once and reused across requests

### Requirement 2

**User Story:** As a developer, I want consistent naming conventions throughout the codebase, so that code is more readable and self-documenting.

#### Acceptance Criteria

1. WHEN reviewing class names THEN all service classes SHALL follow the pattern `<Domain>Service` (e.g., `ContextEngineService`)
2. WHEN reviewing method names THEN all public methods SHALL use clear, descriptive names that indicate their purpose
3. WHEN reviewing variable names THEN all variables SHALL use snake_case and avoid abbreviations except for well-known acronyms
4. WHEN reviewing configuration keys THEN all keys SHALL use consistent naming patterns across YAML and environment variables

### Requirement 3

**User Story:** As a developer, I want the DI container to be properly initialized and managed, so that dependencies are correctly wired and services are properly scoped.

#### Acceptance Criteria

1. WHEN the application starts THEN the DI container SHALL be initialized as a singleton at application startup
2. WHEN a request is processed THEN the container SHALL be reused rather than creating new instances per request
3. WHEN the container is configured THEN all providers SHALL be properly typed and documented
4. WHEN services are instantiated THEN all required dependencies SHALL be injected through constructor parameters

### Requirement 4

**User Story:** As a developer, I want clear architectural layers with well-defined responsibilities, so that the codebase follows established design patterns.

#### Acceptance Criteria

1. WHEN examining the handler layer THEN it SHALL only handle HTTP concerns and delegate business logic to services
2. WHEN examining the service layer THEN it SHALL orchestrate business logic and coordinate between components
3. WHEN examining the client layer THEN it SHALL handle external service communication without business logic
4. WHEN examining the adapter layer THEN it SHALL provide abstraction over external services like AWS and MongoDB

### Requirement 5

**User Story:** As a developer, I want to eliminate code duplication and unused code, so that the codebase is more maintainable and easier to understand.

#### Acceptance Criteria

1. WHEN reviewing the codebase THEN all unused imports SHALL be removed
2. WHEN reviewing the codebase THEN all unused parameters and variables SHALL be removed
3. WHEN reviewing the codebase THEN duplicate logic SHALL be extracted into reusable functions or classes
4. WHEN reviewing the codebase THEN all commented-out code SHALL be removed or documented with context

### Requirement 6

**User Story:** As a developer, I want proper error handling and logging throughout the application, so that issues are easy to diagnose and debug.

#### Acceptance Criteria

1. WHEN an error occurs in the service layer THEN the error SHALL be logged with appropriate context and trace information
2. WHEN an error occurs in the handler THEN it SHALL be translated to an appropriate HTTP response with meaningful error messages
3. WHEN the application processes a request THEN trace IDs SHALL be propagated through all layers for request tracking
4. WHEN logging occurs THEN all log messages SHALL include relevant context such as session ID, business ID, and trace ID

### Requirement 7

**User Story:** As a developer, I want the MCP client container to be properly integrated with the main container, so that MCP dependencies are cleanly managed.

#### Acceptance Criteria

1. WHEN the MCP client container is initialized THEN it SHALL receive configuration from the main container
2. WHEN MCP tools are loaded THEN the tool loader SHALL use the configured MCP client without circular dependencies
3. WHEN the MCP client is used THEN it SHALL be a singleton managed by the DI container
4. WHEN MCP configuration changes THEN the container SHALL properly reflect those changes without requiring application restart

### Requirement 8

**User Story:** As a developer, I want consistent type hints and documentation throughout the codebase, so that the code is self-documenting and easier to understand.

#### Acceptance Criteria

1. WHEN reviewing function signatures THEN all parameters SHALL have type hints
2. WHEN reviewing function signatures THEN all return types SHALL be explicitly specified
3. WHEN reviewing classes THEN all public methods SHALL have docstrings explaining purpose and parameters
4. WHEN reviewing complex logic THEN inline comments SHALL explain the "why" not the "what"

### Requirement 9

**User Story:** As a developer, I want the request/response models to be properly validated and documented, so that API contracts are clear and enforced.

#### Acceptance Criteria

1. WHEN a request is received THEN the Request model SHALL validate all required fields
2. WHEN a response is returned THEN the MCPResponse model SHALL include all required fields with proper types
3. WHEN models are defined THEN they SHALL include docstrings explaining each field
4. WHEN validation fails THEN the handler SHALL return a 400 Bad Request with clear error messages

### Requirement 10

**User Story:** As a developer, I want the configuration management to be centralized and consistent, so that environment-specific settings are easy to manage.

#### Acceptance Criteria

1. WHEN the application starts THEN configuration SHALL be loaded from YAML with environment variable overrides
2. WHEN configuration is accessed THEN all keys SHALL be type-safe and validated
3. WHEN configuration is missing THEN the application SHALL fail fast with clear error messages
4. WHEN configuration changes THEN the application SHALL not require code changes to reflect those changes
