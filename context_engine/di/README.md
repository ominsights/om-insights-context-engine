# Dependency Injection Architecture

## Overview

The DI system uses a layered container architecture for extensibility. The
parent `ContextEngineContainer` is intentionally a pipeline map; detailed
provider wiring lives in responsibility-named sub-containers and route recipe
containers.

```
┌─────────────────────────────────────────────────────────────────────┐
│  CoreInfraContainer (Base Infrastructure)                           │
│  ├── config + runtime overrides                                     │
│  ├── deployment guards                                              │
│  ├── core (SharedLayer AWS clients)                                 │
│  ├── mongo_adapter, session_memory_store, session_checkpoint_store  │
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
│  ├── conversational_query → query profile, executors, recipe, processor │
│  ├── conversational_semantic_cache_continuation → cache-hit recipe stack │
│  ├── structured_extraction → lean tool-only profile, recipe, processor │
│  └── pipeline boundary → cache_interceptor selects query or cache-hit recipe │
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
| `context_engine_container.py` | Thin pipeline-story composition root |
| `containers/caching.py` | Exact/session/tool caches and optional embedding support |
| `containers/context_loading.py` | Session memory, KB loading, cross-session context |
| `containers/fusion.py` | Context planning, prompt assembly, and token-budget fusion |
| `containers/model_routing.py` | Request-aware model selector |
| `containers/answer_quality.py` | Grounding guard and eval-event hook/store |
| `containers/post_turn.py` | Post-response persistence coordinator |
| `recipes/conversational_query.py` | Conversational query profile, executors, recipe, and processor wiring |
| `recipes/conversational_semantic_cache_continuation.py` | Semantic-cache hit profile, executors, recipe, and processor wiring |
| `recipes/structured_extraction.py` | Lean structured extraction profile, recipe, and processor wiring |
| `mcp_server_adapter_container.py` | CE-to-MCP Server adapter boundary |
| `container_manager.py` | Singleton lifecycle management |

## Usage

```python
from context_engine.di import ContainerManager, validate_container_configuration

# Initialize (validates config automatically)
container=ContainerManager.initialize()

# Get route processors
service=container.conversational_query.processor()
semantic_cache_service=container.conversational_semantic_cache_continuation.processor()
extractor=container.structured_extraction.processor()
```

## Extending With New Features

```python
from dependency_injector import providers

class ContextEngineContainer(CoreInfraContainer):
    # Add reusable providers to the smallest matching capability container.
    # Add route recipe wiring to context_engine.di.recipes.{use_case}.
    # The parent should compose sub-containers without preserving aliases.
    answer_quality = providers.Container(AnswerQualityContainer, ...)
```

Rules:
- New foundation/provider-factory behavior belongs in `infra/`.
- New reusable provider belongs in the smallest responsibility-named sub-container.
- New route use cases need a recipe folder, a recipe DI container, and a route handler.
- Keep `context_engine_container.py` readable as the CE pipeline story.
- Keep `core_infra_container.py` readable as the foundation story.
- Do not add parent aliases for recipe-level providers. Use
  `container.{recipe_name}.processor()` or the specific recipe container
  provider directly.
- Do not add a new sub-container until a concern has multiple cohesive providers.
- Concrete imports are allowed inside `context_engine/di/` composition roots only.

## Validation

- `validate_core_configuration()` - Validates core infra only
- `validate_container_configuration()` - Validates core + MCP (full Context Engine)

Custom feature containers should implement their own validation if needed.
