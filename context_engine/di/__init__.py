# context_engine/di/__init__.py
"""
Dependency Injection containers for Context Engine.

Architecture:
- CoreInfraContainer: Base infrastructure (config, stores, LLM, telemetry)
- context_engine.di.infra: Foundation factories, env overlays, guards, validation
- context_engine.di.containers: Responsibility-named feature sub-containers
- context_engine.di.recipes: Route-recipe sub-containers
- ContextEngineContainer: Pipeline-story composition root
- MCPServerAdapterContainer: MCP Server adapter subcontainer
- ContainerManager: Singleton lifecycle management

To extend with new features:
    Add reusable capability wiring to the smallest matching module under
    context_engine.di.containers. Add route recipe wiring under
    context_engine.di.recipes. Expose a parent alias only when an existing
    public provider contract needs it.
    Add provider-factory or deployment-foundation behavior under
    context_engine.di.infra.
"""

from context_engine.di.container_manager import ContainerManager
from context_engine.di.context_engine_container import (
    ContextEngineContainer,
    validate_container_configuration,
)
from context_engine.di.core_infra_container import (
    CoreInfraContainer,
    validate_core_configuration,
)
from context_engine.di.mcp_server_adapter_container import MCPServerAdapterContainer
from context_engine.di.recipes import (
    ConversationalQueryContainer,
    StructuredExtractionContainer,
)

__all__ = [
    "CoreInfraContainer",
    "ContextEngineContainer",
    "MCPServerAdapterContainer",
    "ConversationalQueryContainer",
    "StructuredExtractionContainer",
    "ContainerManager",
    "validate_core_configuration",
    "validate_container_configuration",
]
