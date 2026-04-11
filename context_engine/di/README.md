# Dependency Injection Architecture

## Overview

The DI system uses a layered container architecture for extensibility:

```
┌─────────────────────────────────────────────────────────────────────┐
│  CoreInfraContainer (Base Infrastructure)                           │
│  ├── config (YAML)                                                  │
│  ├── core (SharedLayer AWS clients)                                 │
│  ├── mongo_adapter, session_memory_store, summary_store             │
│  ├── llm (shared)                                                   │
│  └── telemetry_coordinator                                          │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              │ extends
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│  ContextEngineContainer (Feature Container)                         │
│  ├── MCP (tool_cache, mcp_client)                                   │
│  ├── Caching (semantic_cache)                                       │
│  ├── Phases (pre_llm, llm, post_llm)                                │
│  └── context_engine_service                                         │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              │ can extend further
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│  Future: PivotContainer, AnalyticsContainer, etc.                   │
└─────────────────────────────────────────────────────────────────────┘
```

## Files

| File                          | Purpose                                              |
|-------------------------------|------------------------------------------------------|
| `core_infra_container.py`     | Base infrastructure (config, stores, LLM, telemetry) |
| `context_engine_container.py` | Context Engine features (phases, MCP, caching)       |
| `mcp_client_container.py`     | MCP client subcontainer                              |
| `container_manager.py`        | Singleton lifecycle management                       |

## Usage

```python
from context_engine.di import ContainerManager, validate_container_configuration

# Initialize (validates config automatically)
container=ContainerManager.initialize()

# Get services
service=container.context_engine_service()
```

## Extending with New Features

```python
from context_engine.di import CoreInfraContainer
from dependency_injector import providers

class MyFeatureContainer(CoreInfraContainer):
    """Extends core with my feature."""
    
    my_service = providers.Singleton(
        MyService,
        llm=CoreInfraContainer.llm,  # Reuse core LLM
        store=CoreInfraContainer.session_memory_store,
    )
```

## Validation

- `validate_core_configuration()` - Validates core infra only
- `validate_container_configuration()` - Validates core + MCP (full Context Engine)

Custom feature containers should implement their own validation if needed.