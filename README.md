# OmInsights Context Engine

> **Version:** 2.1.0  
> **Tech Stack:** Python 3.11, FastAPI, LangChain, Redis, MongoDB  
> **Port:** 8000  
> **Status:** Production Ready

For first-run setup, use the workspace-root `../.env.local` with `../start_all.sh`.
For standalone runs, use this repo's `.env.example` as a reference template and export
values in your shell.

---

## What This Is

The Context Engine is the **intelligent brain** of OmInsights. It orchestrates every conversation between users and AI assistants for businesses.

**Core Capabilities:**
- **Remembers conversations** - Session memory persists across turns
- **Executes tools** - Calls business-specific and document-aware tools through MCP
- **Plans evidence** - Decides required, optional, missing, or insufficient evidence before MCP provider execution
- **Compresses intelligently** - Summarizes long conversations without losing key facts
- **Persists checkpoints** - Stores durable session snapshots for Redis restoration and bounded cross-session recall

**One sentence:** "The orchestration layer that makes AI assistants smart, contextual, and useful for businesses."

---

## Architecture Overview

### Named Recipe Pipeline

Every CE pipeline-running path resolves to exactly one named recipe. Exact
response-cache hits are the only processor bypass and still stamp
`context_strategy.recipe_name`. A recipe owns its step composition and uses
only the universal step pool under `pipeline/steps/`.
Coarse executors under `pipeline/executors/` handle stable capability
boundaries such as LLM invocation, KB refinement, and post-response
persistence.

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         USER REQUEST                                     │
└─────────────────────────────────────────────────────────────────────────┘
                                  ↓
┌─────────────────────────────────────────────────────────────────────────┐
│ ROUTER                                                                  │
│ query.py or structured_extraction.py                                    │
└─────────────────────────────────────────────────────────────────────────┘
                                  ↓
┌─────────────────────────────────────────────────────────────────────────┐
│ CACHE / RECIPE ENTRY                                                     │
│ query: CacheInterceptor exact-hit / semantic-hit / miss selection        │
│ extract: RecipeRequestProcessor directly                                │
└─────────────────────────────────────────────────────────────────────────┘
                                  ↓
┌─────────────────────────────────────────────────────────────────────────┐
│ RECIPE                                                                  │
│ conversational_query, conversational_semantic_cache_continuation,         │
│ or structured_extraction                                                 │
│ Recipe composes universal steps and its own Pre-LLM profile             │
│ Recipe dependencies are declared in context_engine/di/recipes/          │
└─────────────────────────────────────────────────────────────────────────┘
                                  ↓
┌─────────────────────────────────────────────────────────────────────────┐
│ RESPONSE                                                                │
│ Public CE response or raw structured JSON                               │
└─────────────────────────────────────────────────────────────────────────┘
```

**Why this architecture:**
- New use cases add a route, a recipe folder, and a Pre-LLM profile
- Existing recipes do not contain request-shape branches for other use cases
- Steps are reusable atoms with contracts, timing, warnings, and timeout support
- Structured extraction can stay lean without paying conversational-query latency

---

## Conversational Query Recipe

The full query route uses this canonical order:

```
conversational_query_pre_llm
llm_synthesis
kb_refinement
answer_grounding
post_llm
public_response
```

Semantic response-cache hits use the same endpoint, but the cache interceptor
selects `conversational_semantic_cache_continuation` before any recipe runs.
That recipe builds prompt-ready context from the validated cache payload, then
reuses LLM synthesis, grounding, PostLLM, and public response steps without
running the full conversational Pre-LLM profile.

## Conversational Pre-LLM Profile

### Purpose
Prepare everything the LLM needs to generate a good response.

### Flow
```
┌─────────────────────────────────────────────────────────────────────────┐
│ STEP 1: Load Context (Parallel)                                         │
│ ├─ Session Memory (Redis)                                               │
│ │   ├─ Conversation history (last N messages)                           │
│ │   └─ Rolling summary (compressed context from older turns)            │
│ └─ Business Resources (MongoDB)                                         │
│     └─ Business config, available tools, domain settings                │
│                                                                         │
│ STEP 2: Assemble MCP Context                                            │
│ └─ Combine: request + history + summary + resources                     │
│                                                                         │
│ STEP 3: Execute MCP Tool Stage                                          │
│ ├─ Tool selection and preparation                                       │
│ ├─ CE evidence planning from tool contracts and trusted scope           │
│ ├─ MCP provider execution and artifact materialization                  │
│ └─ Result processing for prompt safety                                  │
│                                                                         │
│ STEP 4: Build Prompt                                                    │
│ └─ Assemble: system prompt + history + tool results + user query        │
└─────────────────────────────────────────────────────────────────────────┘
```

### Real-World Example

**User asks:** "What are the renewal terms in the uploaded document?"

```
STEP 1: Load Context
├─ Redis returns:
│   ├─ history: ["User: Summarize this document", "AI: Here are the key points..."]
│   └─ rolling_summary: "User reviewed an uploaded document"
└─ MongoDB returns:
    └─ business: "Acme Workspace", tools: ["document_search", "template_writer"]

STEP 2: Assemble MCP Context
└─ context = {query: "renewal terms?", history: [...], tools: [...]}

STEP 3: Execute Tools
├─ Tool selected: "document_search"
├─ Tool called: document_search(query="renewal terms", document_id="doc-123")
└─ Tool result: "Renewal requires written notice 30 days before expiry"

STEP 4: Build Prompt
└─ [System: You are the OmInsights assistant...]
   [History: User reviewed an uploaded document...]
   [Tool Result: Renewal notice is required 30 days before expiry...]
   [User: What are the renewal terms in the uploaded document?]
```

### Key Components

| Component | File | Purpose |
|-----------|------|---------|
| Context Loader | `memory/context_loading/context_loader.py` | Load session from Redis |
| Parallel Loader | `memory/context_loading/parallel_context_loader.py` | Load resources, KB, and summaries |
| MCP Server Adapter | `adapters/mcp_server/adapter.py` | Coordinate MCP Server tool discovery, selection, preparation, execution, recovery, materialization, and postprocessing |
| Evidence Planner | `evidence/planner.py` | Plan required/optional evidence from selected MCP tool contracts |
| Prompt Builder | `fusion/prompt/prompt_builder.py` | Assemble final prompt |

### Timeouts & Error Handling

| Operation | Timeout | On Failure |
|-----------|---------|------------|
| Redis load | 5s | Continue with empty history |
| MongoDB load | 5s | Continue with default config |
| Evidence planning | 4s | Record explicit planning status; do not guess document evidence |
| Tool execution | 30s per tool | Skip tool, continue without result |
| Parallel loading | Uses `return_exceptions=True` | Graceful degradation |

---

## Structured Extraction Recipe

The structured extraction route is intentionally lean. It does not load KB,
cross-session summaries, context-plan refinement, or prompt-build artifacts.

```
structured_extraction_pre_llm
structured_response
```

The structured Pre-LLM profile uses:

```
context_needs
mcp_context_assembly
tool_execution
tool_result_pre_llm_result
```

This keeps raw JSON extraction tool-backed and avoids conversational synthesis
latency.

## Where To Add Code

| Need | Location |
|---|---|
| New endpoint/use case | `context_engine/api/routers/*`, `handler.py`, `pipeline/recipes/{use_case}/`, `di/recipes/{use_case}.py` |
| New Pre-LLM capability | `pipeline/steps/pre_llm/*`, then compose it in the recipe's `pre_llm_profile.py` |
| New reusable pipeline step | `pipeline/steps/*` |
| New LLM/KB/grounding/PostLLM implementation | `pipeline/executors/{capability}/` behind the owning protocol |
| New CE -> MCP stage behavior | `adapters/mcp_server/{discovery,selection,preparation,execution,recovery,materialization,postprocessing}` |
| New CE -> Business Service read | `adapters/business_service/` as a narrow capability client |
| New response-cache hit variant | A named recipe plus DI container; keep selection in `CacheInterceptor` unless variants grow enough to justify a selector |

---

## LLM Synthesis Executor

### Purpose
Generate the AI response using the assembled prompt.

### Flow
```
┌─────────────────────────────────────────────────────────────────────────┐
│ STEP 1: Invoke LLM (60s timeout)                                        │
│ ├─ Run in thread pool (asyncio.to_thread)                               │
│ ├─ Pass: system prompt + history + tool results + user query            │
│ └─ Model: Configured in YAML (default: gpt-4o-mini)                     │
│                                                                         │
│ STEP 2: Extract Response                                                │
│ ├─ Get response text (ensure never None)                                │
│ └─ Extract token usage metrics                                          │
│                                                                         │
│ STEP 3: Return to User                                                  │
│ └─ Response returned immediately after LLM completes                    │
└─────────────────────────────────────────────────────────────────────────┘
```

### Real-World Example

**Prompt sent to LLM:**
```
[System] You are the AI assistant for this workspace.
         Be helpful, precise, and clear about when evidence was used.

[Summary] Previous conversation: User reviewed an uploaded document.

[History] 
  User: Summarize this document
  AI: Here are the key terms and dates.

[Tool Result] Document search found: Renewal requires written notice 30 days before expiry

[User] What are the renewal terms in the uploaded document?
```

**LLM Response:**
```
"The uploaded document says renewal requires written notice 30 days before expiry.
I found that in the document evidence used for this answer."
```

### Key Components

| Component | File | Purpose |
|-----------|------|---------|
| LLM Invocation | `pipeline/executors/llm/default_llm_executor.py` | Provider call and response extraction |
| Recipe Processing | `pipeline/processor.py` | Run exactly one named recipe with telemetry and error wrapping |
| Recipe Composition | `pipeline/recipes/conversational_query/recipe.py` | Full conversational query orchestration |
| Structured Extraction | `pipeline/recipes/structured_extraction/recipe.py` | Lean tool-only raw JSON orchestration |

### Timeouts & Error Handling

| Operation | Timeout | On Failure |
|-----------|---------|------------|
| LLM invocation | 60s (configurable) | Raise TimeoutError |
| Response extraction | N/A | Fallback to empty string |

---

## Post-LLM Executor

### Purpose
Persist conversation data for session continuity and bounded cross-session recall. Runs in background after user gets response.

### Flow
```
┌─────────────────────────────────────────────────────────────────────────┐
│ Background Task (fire-and-forget, 50s overall timeout)                  │
│                                                                         │
│ PART A: Session Persistence (Redis) - Every Turn                        │
│ ├─ Save user message + AI response to history                           │
│ ├─ Check if summarization needed:                                       │
│ │   ├─ IF token budget > 80% OR turn count >= 10:                       │
│ │   │   └─ Unified Compress+Rollup (1 LLM call)                         │
│ │   │       - Summarize older messages                                  │
│ │   │       - Keep last 3-4 messages in full                            │
│ │   │       - Update rolling_summary                                    │
│ │   │       - Trim history                                              │
│ │   ├─ ELIF turn count % 5 == 0:                                        │
│ │   │   └─ Rolling Summary Update (1 LLM call)                          │
│ │   │       - Incrementally update summary with recent turns            │
│ │   └─ ELSE:                                                            │
│ │       └─ No LLM call (just save messages)                             │
│ └─ Update metadata (turn_count, total_turns, rolling_summary)           │
│                                                                         │
│ PART B: Session Checkpoint Persistence (MongoDB) - Every 3 Turns        │
│ ├─ Reuse rolling_summary (NO additional LLM call)                       │
│ └─ Write durable checkpoint for Redis TTL restoration and recall        │
└─────────────────────────────────────────────────────────────────────────┘
```

### Real-World Example: 10-Turn Conversation

```
Turn 1:  Save to Redis ✓  |  MongoDB: Skip  |  LLM calls: 0
Turn 2:  Save to Redis ✓  |  MongoDB: Skip  |  LLM calls: 0
Turn 3:  Save to Redis ✓  |  MongoDB: Skip  |  LLM calls: 0
Turn 4:  Save to Redis ✓  |  MongoDB: Skip  |  LLM calls: 0
Turn 5:  Save to Redis ✓  |  MongoDB: Write |  LLM calls: 1 (rolling summary)
Turn 6:  Save to Redis ✓  |  MongoDB: Skip  |  LLM calls: 0
Turn 7:  Save to Redis ✓  |  MongoDB: Skip  |  LLM calls: 0
Turn 8:  Save to Redis ✓  |  MongoDB: Skip  |  LLM calls: 0
Turn 9:  Save to Redis ✓  |  MongoDB: Skip  |  LLM calls: 0
Turn 10: Save to Redis ✓  |  MongoDB: Write |  LLM calls: 1 (compress+rollup)
         └─ History trimmed: Keep last 3-4 messages
         └─ Older messages summarized into rolling_summary
```

### What Gets Stored Where

**Redis (Session Memory):**
```json
{
  "business_id": "acme_workspace",
  "session_id": "user123_abc",
  "history": [
    {"role": "human", "content": "Summarize this document"},
    {"role": "ai", "content": "Here are the key terms and dates..."},
    {"role": "human", "content": "What should I do next?"},
    {"role": "ai", "content": "Here are the next actions to review..."}
  ],
  "meta": {
    "turn_count": 4,
    "total_turns": 14,
    "rolling_summary": "User reviewed an uploaded document, asked for key terms, and discussed next actions."
  }
}
```

**MongoDB (Session Checkpoints):**
```json
{
  "business_id": "acme_workspace",
  "session_id": "user123_abc",
  "session_summary": "User reviewed an uploaded document, asked for key terms, and discussed next actions.",
  "turn_count": 10,
  "last_updated": 1706745600
}
```

### Key Components

| Component | File | Purpose |
|-----------|------|---------|
| Persistence Coordinator | `memory/persistence/persistence_coordinator.py` | Orchestrate all writes |
| Session Memory Store | `memory/session_memory/redis_session_memory_store.py` | Redis operations |
| Session Checkpoint Store | `memory/session_checkpoints/session_checkpoint_store.py` | MongoDB session restoration and cross-session recall |
| Intelligent Compressor | `memory/compression/intelligent_compressor.py` | Entity-preserving compression |

### Timeouts & Error Handling

| Operation | Timeout | On Failure |
|-----------|---------|------------|
| Session persistence | 40s | Log error, continue |
| Session checkpoint persistence | 5s | Log error, continue |
| Overall background task | 50s | Log warning, task cancelled |
| Redis unavailable | N/A | Fallback to in-memory store |
| MongoDB unavailable | N/A | Log warning, skip write |

### Compression Logic

When token budget is exceeded OR turn count reaches threshold:

```
BEFORE COMPRESSION:
├─ history: [msg1, msg2, msg3, msg4, msg5, msg6, msg7, msg8, msg9, msg10]
├─ rolling_summary: "User reviewed an uploaded document..."
└─ token_count: 1400 (> 80% of 1600 budget)

AFTER COMPRESSION:
├─ history: [msg8, msg9, msg10]  ← Keep last 3
├─ rolling_summary: "User reviewed an uploaded document, asked about
│                    key terms, discussed next actions, and confirmed
│                    the document scope..."
└─ token_count: 600 (within budget)
```

---

## Memory System

### Four Layers of Memory

```
┌─────────────────────────────────────────────────────────────┐
│  LAYER 1: Recent Messages (Redis)                           │
│  • Last 3-10 messages in current session                    │
│  • Full detail, no compression                              │
│  • "What were the next actions you mentioned?"              │
├─────────────────────────────────────────────────────────────┤
│  LAYER 2: Rolling Summary (Redis metadata)                  │
│  • Compressed summary of older conversation                 │
│  • Updated every turn or on compression                     │
│  • "User discussed uploaded document terms and next actions"│
├─────────────────────────────────────────────────────────────┤
│  LAYER 3: Session Checkpoints (MongoDB)                     │
│  • Per-session snapshots for restore and cross-session recall│
│  • Written every 3 turns                                    │
│  • Survives after Redis TTL expires (24h)                   │
├─────────────────────────────────────────────────────────────┤
│  LAYER 4: External Resources (BS/MCP adapters)              │
│  • KB entries, tools, and document-backed context           │
│  • Loaded by recipes that include the relevant Pre-LLM steps│
│  • "Available tools: document_search, template_writer..."   │
└─────────────────────────────────────────────────────────────┘
```

### Memory Configuration

| Setting | Default | Purpose |
|---------|---------|---------|
| `max_token_limit` | 1600 | Token budget for history |
| `compression_threshold` | 0.8 | Trigger compression at 80% |
| `rollup_every_n_turns` | 10 | Force rollup every 10 turns |
| `keep_last_messages` | 4 | Messages to keep after rollup |
| `session_ttl_seconds` | 86400 | Redis TTL (24 hours) |

---

## Configuration

### Main Config File: `context_engine/config/context_engine_config.yaml`

```yaml
# LLM Configuration
llm:
  model: "gpt-4o-mini"
  temperature: 0
  timeout_seconds: 60

# Session Memory
session_memory:
  use_inmemory_store: false
  ttl_seconds: 86400
  max_messages: 50

# Memory Management
memory:
  max_token_limit: 1600
  rollup_every_n_turns: 10
  keep_last_messages: 4
  compression_enabled: true
  compression_threshold: 0.8

# Redis
redis:
  host: localhost
  port: 6379

# MongoDB
mongo:
  uri: "mongodb+srv://..."
  db_name: "context-engine"
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/v1/context-engine` | Process conversational query through `conversational_query` |
| POST | `/v1/context-engine/extract` | Run tool-backed structured extraction through `structured_extraction` |
| GET | `/health` | Health check |

### Query Request

```json
{
  "business_id": "acme_workspace",
  "session_id": "user123_abc",
  "query": "What are the renewal terms in the uploaded document?",
  "data_type": "general"
}
```

### Query Response

```json
{
  "response": "The uploaded document says renewal requires written notice...",
  "response_mode": "full_pipeline",
  "debug_logs": []
}
```

---

## Project Structure

```
om-insights-context-engine/
├── context_engine/
│   ├── app.py                          # Lean ASGI entrypoint
│   ├── handler.py                      # Request handler (bridges API to service)
│   │
│   ├── bootstrap/                      # App factory, lifespan, middleware, warmup
│   ├── security/                       # Auth dependencies and startup security guards
│   ├── scope/                          # Trusted evidence-scope policy
│   │   └── evidence_scope.py
│   ├── evidence/                       # CE-owned evidence graph planning
│   │   ├── models.py                   # EvidencePlan, scope, budget, sufficiency contracts
│   │   ├── planner.py                  # Contract-bound deterministic + LLM planner
│   │   └── protocols.py
│   │
│   ├── api/                            # API layer (router-based)
│   │   ├── routes.py                   # Router inclusion
│   │   └── routers/
│   │       ├── query.py                # /v1/context-engine, /v1/metrics
│   │       ├── structured_extraction.py
│   │       └── health.py               # /health, /version
│   │
│   ├── pipeline/                       # Request orchestration, recipes, steps
│   │   ├── processor.py                # Route-facing one-recipe processor
│   │   ├── protocols.py                # Request processor + step contracts
│   │   ├── runner.py                   # Sequential contract-aware step runner
│   │   ├── parallel.py                 # Contract-aware concurrent step group
│   │   ├── recipes/                    # Named route recipes
│   │   ├── executors/                  # Coarse executors used by recipes
│   │   └── steps/                      # Universal capability step pool
│   │
│   ├── memory/
│   │   ├── session_memory/             # Redis session storage
│   │   │   ├── protocols.py            # Narrow external DI contract
│   │   │   ├── base_store.py           # Internal ABC for real stores
│   │   │   ├── redis_session_memory_store.py
│   │   │   ├── inmemory_session_memory_store.py
│   │   │   └── langchain_history_adapter.py
│   │   ├── session_checkpoints/        # MongoDB session restoration/cross-session recall
│   │   │   └── session_checkpoint_store.py
│   │   ├── context_loading/            # Pre-LLM context loading
│   │   ├── compression/                # Compression strategies
│   │   └── persistence/                # Post-LLM persistence
│   │
│   ├── adapters/
│   │   ├── business_service/           # Narrow CE -> BS adapter boundary
│   │   │   ├── transport.py
│   │   │   ├── protocols.py
│   │   │   └── knowledge_base_client.py
│   │   └── mcp_server/                 # CE -> MCP Server adapter boundary
│   │       ├── adapter.py              # Thin tool-stage coordinator
│   │       ├── README.md               # Tool-stage flow map
│   │       ├── protocols.py
│   │       ├── discovery/
│   │       ├── selection/
│   │       ├── preparation/
│   │       ├── execution/
│   │       ├── recovery/
│   │       ├── materialization/
│   │       ├── postprocessing/
│   │       └── transport/
│   │
│   ├── llm/                            # LLM provider wrappers used by DI
│   │   ├── local_deterministic.py
│   │   └── token_aware_openai.py
│   │
│   ├── fusion/
│   │   ├── planning/                   # Query intent, active focus, plan refinement
│   │   ├── assembly/                   # MCPContext and KB-context assembly
│   │   ├── prompt/                     # Prompt composer, builder, message formatter
│   │   └── optimization/               # Token-budget and context-window optimization
│   │
│   ├── models/                         # Shared cross-domain pipeline contracts only
│   │   ├── request.py                  # API request model
│   │   ├── mcp_response.py             # Public/internal response contracts
│   │   ├── mcp_context.py              # Pipeline context model
│   │   ├── phase_results.py            # Pipeline result envelopes
│   │   ├── context_strategy.py         # Response-safe strategy trace
│   │   ├── execution_policy.py         # Request governance
│   │   ├── execution_warning.py        # Degradation warnings
│   │   └── session.py                  # Session/ChatMessage models
│   │
│   ├── config/
│   │   ├── context_engine_config.yaml  # Main YAML source of truth
│   │   └── settings/                   # Typed validated views over YAML
│   │
│   ├── di/                             # Dependency injection
│   │   ├── container_manager.py
│   │   └── context_engine_container.py
│   │
│   ├── grounding/                      # Structural guard + semantic eval telemetry
│   │   └── evaluation/                 # Eval event writers, store, semantic hook
│   └── observability/                  # Telemetry & logging
│
├── pyproject.toml          # Dependency source of truth
└── uv.lock                 # Reproducible lockfile
```

---

## Key Files for Understanding

| File | Purpose |
|------|---------|
| `pipeline/processor.py` | Route-facing telemetry/error wrapper that runs exactly one named recipe |
| `pipeline/recipes/conversational_query/recipe.py` | Canonical conversational query recipe |
| `pipeline/recipes/structured_extraction/recipe.py` | Dedicated structured extraction recipe |
| `{domain}/protocols.py` | Co-located protocol contracts owned by each domain |
| `api/routers/query.py` | API endpoints - easy to add new endpoints |
| `memory/persistence/persistence_coordinator.py` | Post-LLM persistence logic |
| `memory/context_loading/context_loader.py` | Pre-LLM session loading |
| `fusion/prompt/prompt_builder.py` | How prompts are assembled |
| `adapters/mcp_server/adapter.py` | How MCP Server tools are discovered, selected, prepared, evidence-planned, executed, and recovered |
| `evidence/planner.py` | CE-owned evidence graph planning and strict optional-evidence validation |
| `scope/evidence_scope.py` | Trusted document/project evidence-scope policy |
| `config/context_engine_config.yaml` | All configuration |

---

## Extensibility

The Context Engine is designed to be **pluggable** and **lean**:

**Protocol Interfaces**:
- `memory/context_loading/protocols.py` - Swap context loading implementations
- `adapters/mcp_server/protocols.py` - Swap the CE-facing MCP Server tool-stage adapter
- `fusion/protocols.py` - Swap prompt/context assembly implementations
- `memory/persistence/protocols.py` - Swap persistence implementations
- `cache/protocols.py`, `grounding/protocols.py`, and `pipeline/protocols.py` - Keep cache, guard, and facade boundaries plug-and-play

**Router-based API** (`api/routers/`):
- Add new endpoints without touching existing ones
- Each router is independent and testable

**Future Agent Integration**:
```python
# In your agent repo, use Context Engine through the DI entry provider
from context_engine.di.context_engine_container import ContextEngineContainer
from context_engine.memory.context_loading.protocols import ContextLoaderProtocol

# Use default implementation
container = ContextEngineContainer()
engine = container.conversational_query.processor()
response = await engine.process_request(request)

# Or inject custom implementations
custom_loader: ContextLoaderProtocol = MyCustomLoader()
```

Route-level recipe wiring lives under `context_engine/di/recipes/`. Add a new
use case by adding a route, a `pipeline/recipes/{use_case}/` folder, and a
matching `di/recipes/{use_case}.py` container instead of expanding the parent
`ContextEngineContainer`.

---

## Running Locally

```bash
cd om-insights-context-engine
make install

# Set environment variables
cp .env.example .env
# Edit .env with local/test values. `make run` loads it automatically.

# Start server (MCP Server should be running on 8001)
make run
```

Before a container release, run `make setup-codeartifact` and `make release-check`.
The image build uses the configured pip index as a Docker BuildKit secret.

---

## Related Services

| Service | Relationship |
|---------|--------------|
| **MCP Server** | Tool execution - Context Engine calls MCP Server for tools |
| **Business Service** | User management - Provides business/user data |
| **OmInsights UI** | Browser UI - calls Business Service; does not call Context Engine directly |

---

## Quick Reference: What Happens When

| Event | What Happens |
|-------|--------------|
| User sends conversational query | Router → `conversational_query` recipe → response → Post-LLM background work |
| User sends structured extraction | Router → `structured_extraction` recipe → raw JSON response |
| Every turn | Rolling summary updated when configured (1 LLM call) |
| Token budget > 80% | Compression triggered (1 LLM call) |
| Turn 10, 20, 30... | History trimmed, older messages summarized |
| Every 3 turns | Session checkpoint written to MongoDB |
| Redis unavailable | Automatic fallback to in-memory store |
| MongoDB unavailable | Warning logged, write skipped |
