"""Cache subsystem.

The cache package has two runtime planes:
- response cache: wraps the CE query pipeline and may return/continue a turn
- tool cache: runs inside MCP tool execution and only skips tool work

cache/
├── interceptor.py  Public response-cache facade used by handler.py
├── core/           Shared primitives
│   ├── similarity_evaluator.py   Semantic matching primitive
│   ├── embedding_service.py      Local embedding model
│   └── cache_scope.py            Scope key builder
│
├── response/       Response-level cache plane
│   ├── exact_cache.py            Tier 1 exact response cache
│   ├── session_semantic_cache.py Tier 2 session semantic response cache
│   ├── tiered_cache.py           Tier 1 + Tier 2 orchestrator
│   └── stats.py                  Distributed Redis counters
│
├── side_effects/   Response-cache side effects and payload helpers
│
└── tool/           Tool result cache plane
    └── mcp_tool_cache.py         Semantic + exact tool result cache
"""

__all__: list[str] = []
