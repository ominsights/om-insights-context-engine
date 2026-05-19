# MCP Server Adapter

This package is Context Engine's only outbound boundary to MCP Server.

`MCPServerToolStageAdapter` is the thin CE-facing coordinator. It owns the public
`ToolExecutorProtocol` contract and the fixed runtime order; responsibility
delegates own the behavior:

1. `discovery/` loads available MCP tools for the business/domain/tier context.
2. `selection/` chooses tool calls from active tools, conversational skip rules, or LLM selection.
3. `preparation/` hydrates args, dedupes calls, applies policy caps, injects trusted scope, and sets result budgets.
4. `context_engine/evidence/` plans required/optional evidence from selected tool contracts and trusted scope.
5. `materialization/` applies the CE evidence plan and keeps legacy auto-materialization for non-evidence artifacts.
6. `execution/` executes calls, coordinates artifact dependency ordering, and enforces evidence sufficiency.
7. `recovery/` runs bounded retrieval recovery when selected retrieval returns empty.
8. `postprocessing/` normalizes and sanitizes tool results before prompt assembly.
9. `transport/` owns MCP session lifecycle and multi-server transport details.

Evidence rules:
- CE plans evidence; MCP executes provider tools.
- `document_filenames`, filename-only active focus, and document intent are labels only, not retrieval scope.
- Optional evidence is injected only from a validated CE evidence plan.
- Providers must support the exact trusted scope fields CE plans; `document_ids=[]` is an explicit zero-document scope, not a search-all fallback.
- Required evidence failures surface explicit statuses such as `scope_required`, `planner_invalid`, `provider_unavailable`, or `evidence_insufficient`.

Do not add direct MCP HTTP/SSE calls outside this package. New tool-stage
responsibilities should land in the smallest named delegate package and be wired
through `MCPServerToolStageAdapter`, not added as mixins or ad hoc methods.
