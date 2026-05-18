# context_engine/di/__init__.py
"""
Dependency Injection containers for Context Engine.

Architecture:
- CoreInfraContainer: Base infrastructure (config, stores, LLM, telemetry)
- context_engine.di.infra: Foundation factories, env overlays, guards, validation
- ContextEngineContainer: Pipeline-story feature orchestrator
- context_engine.di.containers: Responsibility-named feature sub-containers
- MCPServerIntegrationContainer: MCP Server integration subcontainer
- ContainerManager: Singleton lifecycle management

To extend with new features:
    Add provider wiring to the smallest matching module under
    context_engine.di.containers, then expose a parent alias only when an
    existing public provider contract needs it.
    Add provider-factory or deployment-foundation behavior under
    context_engine.di.infra.
"""

from context_engine.di.container_manager import ContainerManager
from context_engine.di.context_engine_container import (ContextEngineContainer, validate_container_configuration, )
from context_engine.di.core_infra_container import (CoreInfraContainer, validate_core_configuration, )
from context_engine.di.mcp_server_integration_container import MCPServerIntegrationContainer

__all__=[  # Containers
	"CoreInfraContainer", "ContextEngineContainer", "MCPServerIntegrationContainer",  # Lifecycle
	"ContainerManager",  # Validation
	"validate_core_configuration", "validate_container_configuration", ]
