# Pipeline Phase Adapters

## Overview

The Context Engine uses recipe-driven pipeline orchestration. This package owns
the coarse phase adapters that sit inside those recipes:

```
┌─────────────────────────────────────────────────────────────────────┐
│        ContextEnginePipelineOrchestrator (Recipe Selector)          │
│                                                                     │
│  QueryPipelineRecipe → pre_llm → llm → kb_refinement → post_llm    │
└─────────────────────────────────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
┌───────────────┐     ┌─────────────┐     ┌────────────────┐
│ PreLLMPhase   │     │  LLMPhase   │     │  PostLLMPhase  │
│  (Protocol)   │     │  (Protocol) │     │   (Protocol)   │
└───────────────┘     └─────────────┘     └────────────────┘
```

## Protocols (`context_engine/pipeline/phases/protocols.py`)

| Protocol                      | Responsibility                                                 |
|-------------------------------|----------------------------------------------------------------|
| `PreLLMPhaseProtocol`         | Context loading, MCP assembly, tool execution, prompt building |
| `LLMPhaseProtocol`            | Language model invocation                                      |
| `PostLLMPhaseProtocol`        | Persistence (async, non-blocking)                              |
| `KBRefinementPhaseProtocol`   | Optional Pass 2 KB refinement                                  |

`MCPContextAssemblerProtocol` lives with the fusion implementation in
`context_engine/fusion/protocols.py`.

## Default Implementations

```
pipeline/phases/
├── pre_llm/
│   └── default_pre_llm_phase.py    # Thin adapter around pipeline/recipes/pre_llm.py
├── llm/
│   └── default_llm_phase.py        # LangChain LLM invocation
├── kb_refinement/
│   └── default_kb_refinement_phase.py # Optional Pass 2 KB formatting
└── post_llm/
    └── default_post_llm_phase.py   # Background persistence
```

## Extending Phases (Decorator Pattern)

```python
# Example: Add caching to pre-LLM phase
class CachedPreLLMPhase(PreLLMPhaseProtocol):
	def __init__(self, base: PreLLMPhaseProtocol, cache: SemanticCache):
		self.base=base
		self.cache=cache
	
	async def execute(self, request, tracker) -> PreLLMResult:
		cached=await self.cache.get(request.query)
		if cached:
			return cached
		result=await self.base.execute(request, tracker)
		await self.cache.set(request.query, result)
		return result

# Wire in DI container:
# pre_llm_phase = CachedPreLLMPhase(DefaultPreLLMPhase(...), cache)
```

## Swapping LLM Provider

```python
class AnthropicLLMPhase(LLMPhaseProtocol):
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

- **S**ingle Responsibility: Each phase handles ONE concern
- **O**pen/Closed: Add new implementations without modifying orchestrator
- **L**iskov Substitution: Any protocol implementation can replace another
- **I**nterface Segregation: Small, focused protocols
- **D**ependency Inversion: pipeline recipes depend on protocols, not concrete classes
