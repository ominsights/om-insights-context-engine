# Pipeline Executors

## Overview

The Context Engine uses named route recipes. This package owns only the coarse
executors that are still true protocol boundaries inside those recipes:

```
Route -> optional cache entry -> RecipeRequestProcessor -> one named recipe
                              │
        ┌─────────────────────┼─────────────────────┬─────────────────────┐
        ▼                     ▼                     ▼                     ▼
recipe-owned Pre-LLM    LLMExecutorProtocol  Grounding executor   PostLLMExecutorProtocol
profile runner          KB refinement        no-IO guard          background persistence
```

## Protocols (`context_engine/pipeline/executors/protocols.py`)

| Protocol                      | Responsibility                                                 |
|-------------------------------|----------------------------------------------------------------|
| `LLMExecutorProtocol`          | Language model invocation                                      |
| `PostLLMExecutorProtocol`      | Post-response persistence and hooks (async, non-blocking)      |
| `KBRefinementExecutorProtocol` | Optional Pass 2 KB refinement                                  |
| `GroundingGuardExecutor`       | No-IO structural grounding guard orchestration                 |

Pre-LLM is not a phase adapter anymore. Each route recipe owns a named Pre-LLM
profile under its recipe folder, and that profile composes universal steps from
`context_engine/pipeline/steps/`.

Exact response-cache hits are the only path that bypasses
`RecipeRequestProcessor`. Session-semantic cache hits still run the dedicated
`conversational_semantic_cache_continuation` recipe.

## Default Implementations

```
pipeline/executors/
├── llm/
│   └── default_llm_executor.py           # LangChain LLM invocation
├── kb_refinement/
│   └── default_kb_refinement_executor.py # Optional Pass 2 KB formatting
├── grounding/
│   └── grounding_guard_executor.py       # No-IO structural grounding guard
└── post_llm/
    └── default_post_llm_executor.py      # Background persistence
```

## Extension Rule

Prefer adding new capabilities as named recipe steps under `pipeline/steps/`.
Only create a new executor when the capability is a coarse protocol
boundary such as LLM invocation, KB refinement, or PostLLM persistence.
Do not put request-shape branches in existing recipes. Add a new route, a new
recipe folder, and a new Pre-LLM profile when a use case needs a different
composition.

## Swapping LLM Provider

```python
class AnthropicLLMExecutor(LLMExecutorProtocol):
	def __init__(self, client: AnthropicClient, timeout: int = 60):
		self.client=client
		self.timeout=timeout
	
	async def execute(self, messages, context, tracker) -> LLMResult:
		response=await self.client.messages.create(...)
		return LLMResult(response_text=response.content, token_usage=...)
```

## Result Models (models/phase_results.py)

| Model          | Fields                                                                     |
|----------------|----------------------------------------------------------------------------|
| `PreLLMResult` | final_messages, mcp_context, langchain_memory, session_context, debug_logs |
| `LLMResult`    | response_text, token_usage                                                 |

## SOLID Principles

- **S**ingle Responsibility: Each executor handles ONE concern
- **O**pen/Closed: Add new implementations without modifying recipes
- **L**iskov Substitution: Any protocol implementation can replace another
- **I**nterface Segregation: Small, focused protocols
- **D**ependency Inversion: pipeline recipes, steps, and executors depend on protocols, not concrete classes
