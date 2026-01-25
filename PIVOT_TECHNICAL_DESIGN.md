# Context Engine - Pivot Reference

> **Purpose:** Decision document for pivot alignment  
> **Not:** Code specification (that lives in code)

---

## Why This Repo Exists

**Context Engine is the intelligent brain of OmInsights.**

It's not just a query router - it's a smart assistant that:
- Remembers every conversation with the user
- Builds context from past queries to improve future answers
- Intelligently compresses old context without losing meaning
- Routes queries through tiered intelligence (cache → memory → full pipeline)
- Orchestrates tools to answer questions

**One sentence:** "Context Engine is the genius assistant who has read everything, remembers every conversation, and gets faster the more you use it."

---

## Position in the Startup

```
┌─────────────────────────────────────────────────────────────────┐
│                     The Intelligence Layer                       │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  User: "What's the limitation period for property suits?"       │
│                              │                                   │
│                              ▼                                   │
│                     ┌─────────────────┐                         │
│                     │ CONTEXT ENGINE  │ ◀── THIS REPO           │
│                     │                 │                         │
│                     │ 1. Check cache  │ ← NEW: Instant if hit   │
│                     │ 2. Check memory │ ← NEW: Fast if relevant │
│                     │ 3. Full pipeline│ ← Existing: Always works│
│                     │ 4. Learn & cache│ ← Gets smarter          │
│                     └────────┬────────┘                         │
│                              │                                   │
│         ┌────────────────────┼────────────────────┐             │
│         │                    │                    │             │
│         ▼                    ▼                    ▼             │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐         │
│  │   User's    │    │    Past     │    │    MCP      │         │
│  │  Documents  │    │   Memory    │    │   Server    │         │
│  │  (search)   │    │  (context)  │    │   (tools)   │         │
│  └─────────────┘    └─────────────┘    └─────────────┘         │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## The Architecture We Built (And Why It's Great)

### PRE-LLM / LLM / POST-LLM Pattern

We designed a clean 3-phase architecture that separates concerns:

```
┌─────────────────────────────────────────────────────────────────┐
│                    EXISTING ARCHITECTURE                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  PRE-LLM PHASE                                                  │
│  ├─ 1. Load Context (parallel)                                  │
│  │     ├─ Session memory from Redis                             │
│  │     └─ User resources from MongoDB                           │
│  ├─ 2. Assemble MCP Context                                     │
│  ├─ 3. Execute MCP Tools                                        │
│  └─ 4. Build Prompt (with SmartContextManager)                  │
│                                                                  │
│  LLM PHASE                                                      │
│  └─ 5. Invoke LLM (single call)                                 │
│                                                                  │
│  POST-LLM PHASE (async, non-blocking)                           │
│  └─ 6. Persist Turn                                             │
│        ├─ Session memory → Redis                                │
│        ├─ Rolling summary → Session metadata                    │
│        ├─ Intelligent compression (when needed)                 │
│        └─ User intent summary → MongoDB                         │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

**Why this is great:**
- User gets response fast (POST-LLM is fire-and-forget)
- Clean separation of concerns
- Each phase is testable independently
- Compression and rollup happen automatically

### Intelligent Memory System

We built a sophisticated memory system:

| Component | What It Does |
|-----------|--------------|
| `AdaptiveMemoryStrategy` | Short conversations → in-memory, Long → Redis |
| `IntelligentMemoryCompressor` | Extracts entities, compresses with LLM, preserves key facts |
| `SmartContextManager` | Token budget management, relevance ranking, graceful truncation |
| `PersistenceCoordinator` | Rollup every N turns, compression when budget exceeded |

**This stays exactly the same for the pivot.**

---

## Key Decisions Made

### Decision 1: Direct UI Connection

**What:** Admin Portal calls Context Engine directly for queries.

**Why:**
- Clean separation: Business Service = data, Context Engine = intelligence
- No unnecessary hops
- Lambda-friendly: each service independent

### Decision 2: Context Engine Writes Query Results

**What:** Context Engine writes to `queries` collection directly.

**Why:**
- Already has MongoDB access for memory/cache
- Keeps query flow self-contained
- Query results become part of user's memory

### Decision 3: Continuous Memory with Intelligent Compression

**What:** User memory is continuous (not per-session). Old context is compressed, not deleted.

**Why:**
- Professional work spans days/weeks - user shouldn't re-explain context
- "What did I find last week about that case?" must work
- Intelligent compression keeps relevant info, reduces noise

**How it works:**
- Recent queries: Full detail retained
- Older queries: Summarized by compression agent
- Very old: Key facts only
- Never fully deleted (unless user requests)

### Decision 4: Semantic Context Retrieval

**What:** When processing a query, retrieve RELEVANT past context (not just recent).

**Why:**
- User asking about "property limitation" should pull past property queries
- Even if last 5 queries were about different topics
- Semantic similarity > recency

### Decision 5: Tiered Query Routing (NEW for Pivot)

**What:** Route queries through intelligence tiers before hitting full pipeline.

**Why:**
- 60-70% of queries might be answerable from cache/memory
- Tier 1 (cache): 5ms vs Tier 3 (full): 3000ms = 600x faster
- Cost reduction: Skip LLM calls when possible
- System gets smarter with usage

---

## NEW: Intelligent Query Router

### The Tiered Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    ENHANCED ARCHITECTURE                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │  NEW: INTELLIGENT ROUTER (PRE-PRE-LLM)                  │   │
│  │                                                          │   │
│  │  Query arrives → Generate embedding → Score tiers        │   │
│  │                                                          │   │
│  │  TIER 1: Query Cache                                     │   │
│  │  ├─ Semantic match to previously answered queries        │   │
│  │  ├─ Threshold: 0.95 similarity                           │   │
│  │  ├─ Latency: ~5ms                                        │   │
│  │  └─ If hit → Return cached answer instantly              │   │
│  │                     │ No match                           │   │
│  │                     ▼                                    │   │
│  │  TIER 2: Memory Synthesis (Phase 2)                      │   │
│  │  ├─ Semantic search across past query summaries          │   │
│  │  ├─ Threshold: 0.85 similarity                           │   │
│  │  ├─ Latency: ~100ms + light LLM                          │   │
│  │  └─ If hit → Synthesize from past context                │   │
│  │                     │ No match                           │   │
│  │                     ▼                                    │   │
│  │  TIER 3: Full Pipeline (Existing)                        │   │
│  │  ├─ PRE-LLM → LLM → POST-LLM                             │   │
│  │  ├─ Latency: ~2-5 seconds                                │   │
│  │  └─ Always works, most expensive                         │   │
│  │                                                          │   │
│  └─────────────────────────────────────────────────────────┘   │
│                              │                                  │
│                              ▼                                  │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │  EXISTING: PRE-LLM / LLM / POST-LLM (unchanged)         │   │
│  │  (Only reached if Tier 1 & 2 miss)                       │   │
│  └─────────────────────────────────────────────────────────┘   │
│                              │                                  │
│                              ▼                                  │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │  ENHANCED: POST-LLM (small addition)                    │   │
│  │  └─ After Tier 3, update query cache for future hits    │   │
│  └─────────────────────────────────────────────────────────┘   │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### Decision 6: LLM Quality Gate for Cache

**What:** Before returning a cached answer, use a light LLM call to verify relevance.

**The Problem:**
```
Cached: "What's limitation for property suits?" → "12 years"
New:    "What's limitation for property suits in commercial disputes?"
Similarity: 0.96 (high!)
But answer is WRONG (commercial disputes have different rules)
```

**Solution:** Quality gate evaluates "Is this cached answer actually relevant?"

**Why:**
- Professional domains: Wrong answers erode trust
- Similarity alone can't catch contextual differences
- Small latency cost (~200ms) for big accuracy gain
- Builds trust - users never get irrelevant cached responses

**Trade-off accepted:**
- Without gate: 5ms cache response (but some wrong)
- With gate: 200ms cache response (but always relevant)
- Worth it for professional tools where accuracy matters

### MVP Scope

| Tier | MVP | Phase 2 |
|------|-----|---------|
| Tier 1: Query Cache + Quality Gate | ✅ Implement | Enhance |
| Tier 2: Memory Synthesis | ❌ Skip | ✅ Implement |
| Tier 3: Full Pipeline | ✅ Existing | Unchanged |

**Rationale:** Tier 1 with quality gate gives accuracy + speed. Existing session memory already provides some Tier 2 benefits.

### Cache Strategy

| Aspect | Decision |
|--------|----------|
| Scope | Per-user (no cross-user sharing) |
| Storage | Redis with vector similarity |
| TTL | 24 hours |
| Invalidation | On document upload |
| Similarity threshold | 0.90 (lower because gate catches false positives) |
| Quality threshold | 8/10 from LLM gate |
| Skip gate when | Similarity > 0.99 (near-exact match) |

### Cache Invalidation

```
When to invalidate:
1. User uploads new document → Clear all cache for user
2. TTL expires (24h) → Auto-expire
3. User explicitly refreshes → Clear specific query

Simple: document_upload event → clear user cache
```

---

## Memory Architecture

### Three Layers of Memory

```
┌─────────────────────────────────────────────────────────────────┐
│                     USER MEMORY LAYERS                           │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  LAYER 1: IMMEDIATE CONTEXT (Current conversation)              │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │  • Last 5-10 queries in current session                  │   │
│  │  • Full detail, no compression                           │   │
│  │  • Used for follow-up questions                          │   │
│  │  • "What about the second case you found?"               │   │
│  └─────────────────────────────────────────────────────────┘   │
│                                                                  │
│  LAYER 2: RECENT MEMORY (Past few days)                         │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │  • Queries from past 7 days                              │   │
│  │  • Lightly compressed (key facts + results)              │   │
│  │  • Semantically retrieved when relevant                  │   │
│  │  • "What was that limitation period from Tuesday?"       │   │
│  └─────────────────────────────────────────────────────────┘   │
│                                                                  │
│  LAYER 3: LONG-TERM MEMORY (Historical)                         │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │  • All past queries, heavily compressed                  │   │
│  │  • Summaries only, key findings                          │   │
│  │  • Retrieved only when highly relevant                   │   │
│  │  • "You researched property disputes 3 months ago..."    │   │
│  └─────────────────────────────────────────────────────────┘   │
│                                                                  │
│  NEW: QUERY CACHE (Fast path)                                   │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │  • Exact/semantic matches to past queries                │   │
│  │  • Full response cached                                  │   │
│  │  • 24h TTL, invalidate on doc upload                     │   │
│  │  • "What's limitation for property suits?" → Instant     │   │
│  └─────────────────────────────────────────────────────────┘   │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## What We KEEP (Almost Everything)

| Component | Purpose | Pivot Change |
|-----------|---------|--------------|
| `service/context_engine_service.py` | Main orchestration | Add router wrapper |
| `memory/adaptive_memory_strategy.py` | Smart memory selection | No change |
| `memory/intelligent_compressor.py` | Compress context | No change |
| `memory/persistence_coordinator.py` | Post-LLM persistence | Add cache update |
| `memory/context_loader.py` | Load context | Source: user docs |
| `cache/semantic_cache.py` | Cache similar queries | Enhance for query cache |
| `fusion/smart_context_manager.py` | Token budget management | No change |
| `fusion/prompt_builder.py` | Build prompts | No change |
| `agents/summarizer_agent.py` | Summarize | No change |
| `agents/compression_agent.py` | Compress | No change |

## What We REMOVE

| Component | Why |
|-----------|-----|
| Channel gateway integration | No WhatsApp |
| `memory/business_memory/` | No business entity context |
| Phone-based session keys | Use user_id instead |
| Multi-channel routing | Single web interface |

## What We ADD

| Component | Purpose |
|-----------|---------|
| `service/query_router.py` | Tiered routing (cache → memory → full) |
| `cache/query_cache.py` | Store/retrieve cached Q&A pairs |
| Cache invalidation hooks | Clear cache on doc upload |

---

## Data Ownership

| Collection | Context Engine Role |
|------------|---------------------|
| `queries` | ✅ WRITES (query results) |
| `user_memory` | ✅ WRITES (compressed memory) |
| `query_cache` | ✅ WRITES (cached Q&A) |
| `users` | READ (tier check for quota) |
| `documents` | READ (metadata) |
| `document_chunks` | READ (for context) |

---

## Pivot Changes Summary

| Aspect | Before (WhatsApp) | After (Web) | Effort |
|--------|-------------------|-------------|--------|
| Session identity | Phone number | User ID | Small |
| Memory management | Same | Same | None |
| Compression | Same | Same | None |
| Semantic cache | Same | Enhanced for query cache | Small |
| Context source | Business data | User docs | Medium |
| Channel handling | Gupshup/WhatsApp | Direct HTTP | Remove code |
| Query routing | Direct to pipeline | Tiered (cache → full) | Medium |

**Bottom line:** Core intelligence stays. Add smart routing layer on top.

---

## Metrics to Track

| Metric | Purpose |
|--------|---------|
| `query_route` | Which tier handled: cache_hit, memory_hit, full_pipeline |
| `cache_hit_rate` | Percentage of queries served from cache |
| `latency_by_route` | p50, p95, p99 per tier |
| `cost_saved` | Estimated LLM cost avoided by cache hits |
| `compression_ratio` | How much memory is being compressed |

---

## Code-to-README Mapping

| This Document Says | Code Location | Status |
|--------------------|---------------|--------|
| Query routing | `service/query_router.py` | ✅ IMPLEMENTED |
| Query cache | `cache/query_cache.py` | ✅ IMPLEMENTED |
| Main orchestration | `service/context_engine_service.py` | ✅ EXISTS |
| Memory management | `memory/` | ✅ EXISTS |
| Intelligent compression | `memory/intelligent_compressor.py` | ✅ EXISTS |
| Adaptive memory | `memory/adaptive_memory_strategy.py` | ✅ EXISTS |
| Context loading | `memory/context_loader.py` | ✅ EXISTS |
| Semantic cache | `cache/semantic_cache.py` | ✅ EXISTS |
| Prompt building | `fusion/prompt_builder.py` | ✅ EXISTS |
| Smart context | `fusion/smart_context_manager.py` | ✅ EXISTS |

---

## Summary

**Context Engine = The genius assistant that gets smarter over time**

What makes it intelligent:
- **Tiered routing:** Cache → Memory → Full pipeline (fast path when possible)
- **Continuous memory:** Never forgets, compresses intelligently
- **Semantic retrieval:** Finds relevant past context, not just recent
- **Self-improving:** Cache hit rate increases with usage

What stays the same:
- PRE-LLM / LLM / POST-LLM architecture
- Intelligent compression
- Adaptive memory strategy
- Smart context management

What changes:
- Add query router (PRE-PRE-LLM layer) ✅ IMPLEMENTED
- Add query cache ✅ IMPLEMENTED
- Session identity: phone → user_id
- Context source: business → user docs

---

## Implementation Status

### Phase 3: Context Engine ✅ COMPLETE

| Component | File | Status |
|-----------|------|--------|
| Query Cache | `cache/query_cache.py` | ✅ |
| Query Router | `service/query_router.py` | ✅ |
| Router-Enabled Engine | `service/query_router.py` | ✅ |
| Cache Invalidation | `cache/query_cache.py` | ✅ |
| Quality Gate | `service/query_router.py` | ✅ |

### Test Results

```
✅ Query Cache tests passed
✅ Similarity Computation tests passed
✅ Route Decision tests passed
✅ Query Router tests passed
✅ Router-Enabled Engine tests passed

Total: 5/5 tests passed
```
