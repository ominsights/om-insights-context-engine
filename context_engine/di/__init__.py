# context_engine/di/__init__.py
"""
Dependency Injection containers for Context Engine.

Architecture:
- CoreInfraContainer: Base infrastructure (config, stores, LLM, telemetry)
- ContextEngineContainer: Feature container extending CoreInfraContainer
- MCPClientContainer: MCP client subcontainer
- ContainerManager: Singleton lifecycle management

To extend with new features:
    class MyFeatureContainer(CoreInfraContainer):
        my_service = providers.Singleton(MyService, llm=CoreInfraContainer.llm)
"""

from context_engine.di.core_infra_container import (
    CoreInfraContainer,
    validate_core_configuration,
)
from context_engine.di.context_engine_container import (
    ContextEngineContainer,
    validate_container_configuration,
)
from context_engine.di.mcp_client_container import MCPClientContainer
from context_engine.di.container_manager import ContainerManager

__all__ = [
    # Containers
    "CoreInfraContainer",
    "ContextEngineContainer",
    "MCPClientContainer",
    # Lifecycle
    "ContainerManager",
    # Validation
    "validate_core_configuration",
    "validate_container_configuration",
]
