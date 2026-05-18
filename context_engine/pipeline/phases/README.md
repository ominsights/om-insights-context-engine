# Pipeline Phase Adapters

## Overview

The Context Engine uses recipe-driven pipeline orchestration. This package owns
the coarse phase adapters that sit inside those recipes:

```
┌─────────────────────────────────────────────────────────────────────┐
│        ContextEnginePipelineOrchestrator (Recipe Selector)          │
│                                                                     │
│  QueryPipelineRecipe → pre_llm → llm → kb_refinement → grounding  │
│                      → public_response → post_llm                  │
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
| `PostLLMPhaseProtocol`        | Post-response persistence and hooks (async, non-blocking)      |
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

## Extension Rule

Prefer adding new capabilities as named recipe steps under `pipeline/steps/`.
Only create a new phase adapter when the capability is a coarse protocol
boundary such as LLM invocation, KB refinement, or PostLLM persistence.
Do not put request-shape branches in `ContextEnginePipelineOrchestrator`.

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
- **D**ependency Inversion: pipeline recipes, steps, and phase adapters depend on protocols, not concrete classes
