# MCP Server Adapter

This package is Context Engine's only outbound boundary to MCP Server.

`MCPServerToolStageAdapter` is the thin CE-facing coordinator. It owns the public
`ToolExecutorProtocol` contract and the fixed runtime order; responsibility
delegates own the behavior:

1. `discovery/` loads available MCP tools for the business/domain/tier context.
2. `selection/` chooses tool calls from active tools, conversational skip rules, or LLM selection.
3. `preparation/` hydrates args, dedupes calls, applies policy caps, injects trusted scope, and sets result budgets.
4. `execution/` executes calls and coordinates artifact dependency ordering.
5. `recovery/` runs bounded retrieval recovery when selected retrieval returns empty.
6. `materialization/` inserts safe provider tools when consumers require declared artifacts.
7. `postprocessing/` normalizes and sanitizes tool results before prompt assembly.
8. `transport/` owns MCP session lifecycle and multi-server transport details.

Do not add direct MCP HTTP/SSE calls outside this package. New tool-stage
responsibilities should land in the smallest named delegate package and be wired
through `MCPServerToolStageAdapter`, not added as mixins or ad hoc methods.
