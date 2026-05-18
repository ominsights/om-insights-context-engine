# Dependency Injection Architecture

## Overview

The DI system uses a layered container architecture for extensibility. The
parent `ContextEngineContainer` is intentionally a pipeline map; detailed
provider wiring lives in responsibility-named sub-containers.

```
┌─────────────────────────────────────────────────────────────────────┐
│  CoreInfraContainer (Base Infrastructure)                           │
│  ├── config + runtime overrides                                     │
│  ├── deployment guards                                              │
│  ├── core (SharedLayer AWS clients)                                 │
│  ├── mongo_adapter, session_memory_store, summary_store             │
│  ├── model-provider roles                                           │
│  └── telemetry_coordinator                                          │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              │ extends
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│  ContextEngineContainer (Feature Container)                         │
│  ├── caching → cache policy, tool cache, optional embeddings        │
│  ├── mcp → tool discovery, selection, execution, recovery           │
│  ├── context_loading → memory, KB, cross-session context            │
│  ├── fusion → planning, prompt composition, budget management       │
│  ├── model_routing → request-aware model selection                  │
│  ├── answer_quality → grounding guard, eval event hooks             │
│  ├── post_turn → memory/summary persistence                         │
│  ├── phases → pre_llm, llm, kb_refinement, post_llm                 │
│  └── pipeline boundary → context_engine_service alias, cache_interceptor │
└─────────────────────────────────────────────────────────────────────┘
```

## Files

| File | Purpose |
|------|---------|
| `core_infra_container.py` | Thin base-infra map: config, clients, stores, model roles, telemetry |
| `infra/config_overrides.py` | Runtime env overlays onto checked-in YAML config |
| `infra/config_values.py` | Shared DI config lookup and coercion helpers |
| `infra/deployment_guards.py` | Startup/deployment safety guards such as CE DB ownership |
| `infra/llm_factory.py` | Role-based model-provider construction |
| `infra/memory_store_factory.py` | Redis vs in-memory session-store and async Redis factories |
| `infra/validation.py` | Core infrastructure configuration validation |
| `context_engine_container.py` | Thin pipeline-story orchestrator and public provider aliases |
| `containers/caching.py` | Exact/session/tool caches and optional embedding support |
| `containers/context_loading.py` | Session memory, KB loading, cross-session context |
| `containers/fusion.py` | Context planning, prompt assembly, and token-budget fusion |
| `containers/model_routing.py` | Request-aware model selector |
| `containers/answer_quality.py` | Grounding guard and eval-event hook/store |
| `containers/post_turn.py` | Post-response persistence coordinator |
| `mcp_server_adapter_container.py` | CE-to-MCP Server adapter boundary |
| `container_manager.py` | Singleton lifecycle management |

## Usage

```python
from context_engine.di import ContainerManager, validate_container_configuration

# Initialize (validates config automatically)
container=ContainerManager.initialize()

# Get services
service=container.context_engine_service()
```

## Extending With New Features

```python
from dependency_injector import providers

class ContextEngineContainer(CoreInfraContainer):
    # Add providers to the smallest matching sub-container first.
    # The parent should only wire pipeline phase/cache boundaries or preserve aliases.
    answer_quality = providers.Container(AnswerQualityContainer, ...)
```

Rules:
- New foundation/provider-factory behavior belongs in `infra/`.
- New provider belongs in the smallest responsibility-named sub-container.
- Keep `context_engine_container.py` readable as the CE pipeline story.
- Keep `core_infra_container.py` readable as the foundation story.
- Preserve public provider aliases when moving existing providers.
- Do not add a new sub-container until a concern has multiple cohesive providers.
- Concrete imports are allowed inside `context_engine/di/` composition roots only.

## Validation

- `validate_core_configuration()` - Validates core infra only
- `validate_container_configuration()` - Validates core + MCP (full Context Engine)

Custom feature containers should implement their own validation if needed.
