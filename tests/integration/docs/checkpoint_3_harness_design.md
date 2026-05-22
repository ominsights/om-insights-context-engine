# Checkpoint 3: Harness Design

Status: approval-ready design. No runner, uploader, or live query code is implemented in this checkpoint.

Purpose: define the repeatable one-command integration harness that will execute the Checkpoint 2 corpus and query matrix against live CE/MCP runtime, with FP used only to produce searchable chunks and embeddings.

## Reviewed Runtime Anchors

| Runtime Anchor | Current Fact Used By Harness |
|---|---|
| `start_all.sh` | Starts BS `:8005`, CE `:8000`, MCP `:8001`, FP `:8002`, writes logs under `/Users/yaswanthmuppala/Om_Projects/logs` |
| CE health/auth | `/health` exposes Mongo, Redis, cache tier, and admission-control status. `POST /v1/context-engine` requires `X-API-Key` only when `CE_API_KEY` is set, so the harness must auto-send it from env when present |
| CE response contract | `success`, `data.response`, `data.tools_used`, `data.sources`, `data.context_strategy`, `data.execution_warnings`, and `data.cache` are the public assertions surface |
| CE evidence strategy | `data.context_strategy.actual` carries `evidence_planning_status`, `evidence_plan`, `tool_calls_count`, `tool_result_count`, `cache_hit`, `cache_tier`, and grounding counters |
| MCP health | `/health` exposes Mongo connectivity |
| MCP tool gateway | Runtime clients see two meta-tools, `get_available_tools` and `execute_tool`; local preflight can verify seeded tool definitions directly in MongoDB `mcp-server.tools` |
| MCP `document_search` | Public tool result includes `results`, `total`, `search_strategy`, and scope metadata. Vector hit count/top score are emitted in MCP logs, not CE sources |
| FP local worker | `POST /process` executes the same worker pipeline used after BS handoff |
| FP completion contract | default-mode `completed` means parsed, chunked, embedded, published to MongoDB `business-service.document_chunks`, and searchable by tenant |
| FP chunk contract | Published chunks carry `business_id`, `document_id`, `document_filename`, `embedding`, `embedding_provider`, `embedding_model`, `embedding_dimensions`, `vertical`, and `searchable=true` |
| MCP project scope | Project-scoped search resolves document IDs from `business-service.documents` by `business_id` and `project_id`; fixture document metadata must include stable `project_id` |
| BS upload route | available as optional parity/canary path, but not primary because BS/UI are out of scope for this QA |

## Second-Pass Harness Quality Fixes

This rereview found a few places where the first design was directionally right but not strict enough to catch real CE/MCP defects.

| Gap | Design Correction |
|---|---|
| Vector readiness was too loosely defined | Require either raw MCP probe output plus correlated MCP log metrics, or classify vector readiness as `indeterminate`; do not infer vector health from CE sources alone |
| Harness defects could be mixed with product defects | Reports must separate `harness_status` from `product_verdict` so broken setup, missing embeddings, bad seed data, or unavailable logs do not look like weak CE answers |
| Seed contracts were underspecified | Define minimum Mongo fields for documents, projects, KB entries, and session checkpoints before writing runner code |
| Auth/header behavior was implicit | CE client must include `X-API-Key` when `CE_API_KEY` exists, and record whether auth was active in the environment snapshot |
| Tool catalog preflight was ambiguous | Validate seeded tools from MongoDB for deterministic local preflight; use MCP gateway only for execution probes |
| Legal `data_type` would fail request validation | Use `domain=legal` for vertical/tool routing, but `data_type=general` until the CE request enum formally supports `legal` |
| Latency policy stopped at query assertions | Add phase-level timeouts, retries, and latency-risk flags so slow ingestion/probes do not hang the suite |
| Judge could mask deterministic failures | LLM judge must emit a fixed JSON schema and can only add subjective quality verdicts after deterministic checks pass |
| Logs could be over-attributed | Every query must carry a run-prefixed `request_id`, `query_id`, and time window so log findings map to one query or to setup |
| Artifacts could leak secrets or excessive text | Reports must redact env secrets and keep raw responses/chunks local to the run folder; human summaries cite snippets only when needed |

## Primary Harness Decision

Use direct local FP handoff as the primary ingestion path:

1. Generate deterministic legal fixture files from `manifests/corpus_manifest.json`.
2. Write raw files to the local storage path using the same storage-key convention BS uses.
3. Insert scoped QA document metadata into `business-service.documents`.
4. Call FP `POST /process` for each document.
5. Wait for `documents.status == completed`.
6. Prove chunks exist, embeddings exist, and chunks are tenant-visible only after completion.

Reason: this exercises the real FP worker pipeline without making BS auth, entitlement, and upload UX part of the CE/MCP quality signal. BS upload can still be run as a single optional smoke check using the existing FP canary pattern.

## One-Command Contract

Target command:

```bash
python3 -m tests.integration.run
```

Planned useful options:

```bash
python3 -m tests.integration.run --phase all
python3 -m tests.integration.run --phase probes
python3 -m tests.integration.run --phase main-qe
python3 -m tests.integration.run --include-cache-branch
python3 -m tests.integration.run --endpoint direct-ce
python3 -m tests.integration.run --endpoint bs-proxy-smoke
python3 -m tests.integration.run --skip-llm-judge
python3 -m tests.integration.run --validate-only
python3 -m tests.integration.run --dry-run
python3 -m tests.integration.run --no-start-services
python3 -m tests.integration.run --run-id ce-mcp-qa-YYYYMMDD-HHMMSS
```

If a CE virtualenv is activated and exposes `python`, `python -m tests.integration.run` is equivalent. The local shell on this machine currently exposes `python3`, not bare `python`.

Defaults:

- Endpoint: direct CE `http://localhost:8000`.
- Main QE cache policy: set `metadata.execution_policy.skip_cache=true` or use unique sessions.
- Cache branch: run separately with `allow_semantic_response_cache=true` where expected.
- Business IDs and user IDs come from the Checkpoint 2 manifests.
- Cleanup is scoped to QA-owned IDs only. No global database wipe.
- `--validate-only` checks manifests, runtime contracts, and seed-plan consistency without writing documents or calling CE.
- `--dry-run` prints planned phases, IDs, cleanup filters, document paths, and query counts without mutating Mongo/Redis.
- `--no-start-services` assumes `start_all.sh` was already run and only verifies health.

## Proposed Module Layout

| File | Responsibility |
|---|---|
| `tests/integration/run.py` | CLI entrypoint and phase orchestration |
| `tests/integration/config.py` | Local URLs, Mongo/Redis config, paths, timeouts |
| `tests/integration/environment.py` | Runtime discovery, env snapshot, API-key/header handling, service health |
| `tests/integration/models.py` | Typed corpus/query/result/assertion/report models |
| `tests/integration/state.py` | Scoped QA cleanup, run IDs, log cursor offsets |
| `tests/integration/seed_data.py` | Deterministic Mongo seed documents for projects, KB entries, and session checkpoints |
| `tests/integration/fixture_generation.py` | Deterministic legal document rendering from corpus manifest |
| `tests/integration/ingestion.py` | Raw storage writes, metadata seed, FP `/process`, completion polling |
| `tests/integration/retrieval_probes.py` | Known phrase and vector-index readiness probes |
| `tests/integration/mcp_probe_client.py` | Raw MCP `execute_tool` probes for `document_search`, with log fallback for vector metrics |
| `tests/integration/ce_client.py` | Direct CE request builder and response capture |
| `tests/integration/query_executor.py` | Sequential main matrix and cache branch execution |
| `tests/integration/assertions.py` | Deterministic assertions for tools, sources, evidence, warnings, latency, known answers |
| `tests/integration/llm_judge.py` | LLM-as-judge evaluator for subjective answer quality |
| `tests/integration/log_analyzer.py` | CE/MCP/FP/BS log scan from run cursor offsets |
| `tests/integration/redaction.py` | Secret, API key, token, and excessive-text redaction for reports |
| `tests/integration/reporting.py` | Markdown and JSON report generation |

No production CE/MCP code should import this package.

## Seed Data Contracts

The runner should seed only QA-owned records and should validate the inserted shape before ingestion.

| Record | Minimum Required Fields |
|---|---|
| Project | `_id`, `project_id`, `business_id`, `user_id`, `name`, `domain=legal`, `status=active`, `suite_id`, `run_id`, `created_at`, `updated_at` |
| Document metadata | `_id`, `document_id`, `business_id`, `user_id`, `project_id`, `filename`, `original_filename`, `mime_type`, `file_size`, `s3_key`, `storage_key`, `status=uploaded`, `vertical=legal`, `metadata.document_type`, `metadata.project_id`, `metadata.suite_id`, `metadata.run_id`, `created_at`, `updated_at` |
| FP process payload | `document_id`, `business_id`, `user_id`, `filename`, `mime_type`, `s3_key`, `file_size`, `vertical=legal`, and metadata carrying `project_id`, `document_type`, `suite_id`, `run_id` |
| KB entry | `_id`, `entry_id`, `business_id`, `entry_type=checklist`, `title`, `description`, `scope`, `scope_ref`, `content_inline`, `content_hash`, `content_preview`, `token_count`, `status=active`, `is_active=true`, `auto_apply`, `applicable_tools`, `priority`, `created_by`, `created_at`, `updated_at` |
| Session checkpoint | `business_id`, `data_type=general`, `user_id`, `session_id`, `session_summary`, `turn_count`, `recent_messages`, `last_updated`, `suite_id`, `run_id` |

Important details:

- Document `_id` and `document_id` should both equal the manifest document ID unless runtime verification shows a stricter production convention. FP status updates and MCP scope resolution tolerate both forms when they are aligned.
- Project scope quality depends on `business-service.documents.project_id`; chunks do not need top-level `project_id` for MCP project resolution.
- KB seeding should mirror Business Service `knowledge_base_entries` inline content documents instead of inventing a CE-only store.
- Session checkpoint seeding must use a different `session_id` from the active query session so cross-session loading has something to load and can prove it does not read the current session.

## Request And Trace Contract

Each CE request should use:

- `request_id`: `<run_id>:<query_id>:<attempt>`.
- `query_id`: same stable value in `metadata.integration.query_id`.
- `business_id`, `user_id`, `session_id`, `domain=legal`, `tier=enterprise`, `data_type=general`.
- `filters.document_ids` from `request_scope.document_ids`.
- `filters.project_id` from `request_scope.project_id`.
- `metadata.execution_policy.skip_cache=true` for main QE unless the query belongs to the cache branch.
- `metadata.integration` with `suite_id`, `run_id`, `query_id`, `persona`, `workflow`, and expected evidence status.

The CE client must record the exact request body and headers after redaction. If `CE_API_KEY` is present, it must send `X-API-Key`; if not present, it must record `auth_mode=disabled-local`.

Current CE validation allows `data_type` values such as `general`, `sales`, `finance`, etc., but not `legal`. The suite should not add `legal` as a client-side convention unless the production request contract changes first.

The generated `request_id` must remain under CE's 100-character request-model limit. Use compact run IDs if needed, and keep longer trace metadata under `metadata.integration`.

## Defect Classification

Every query result should carry two separate verdicts:

| Field | Meaning |
|---|---|
| `harness_status` | Whether setup, ingestion, probes, logging, and evaluation machinery were trustworthy for this query |
| `product_verdict` | Whether CE/MCP behavior satisfied the query expectations |

Examples:

- Missing vector index before QE: `harness_status=blocked`, `product_verdict=not_evaluated`.
- FP completed but published zero chunks: `harness_status=blocked`, `product_verdict=not_evaluated`.
- Correct chunks exist but CE picks the wrong tool: `harness_status=pass`, `product_verdict=fail`.
- CE answers correctly but takes 27 seconds: `harness_status=pass`, `product_verdict=degraded`.
- MCP log unavailable for vector probe: `harness_status=degraded`, vector-readiness assertion `indeterminate`.

## Phase Gates

### Phase 1: Preflight

Check:

- CE `/health` is healthy.
- MCP `/health` is healthy.
- FP `/health` is healthy.
- MongoDB is reachable.
- Redis is reachable.
- MCP tool catalog contains the six expected seeded tools.
- CE request auth mode is known: `X-API-Key` configured from `CE_API_KEY`, or local auth disabled.
- Local storage root for FP raw files is discovered and writable.
- MongoDB vector index exists on `business-service.document_chunks`.
- FP chunk embedding dimensions, provider, and model expectations are compatible with MCP embedding settings.
- If cache branch is requested, CE health reports Tier 2 enabled and policy opt-in required.

Fail fast if CE, MCP, FP, Mongo, or Redis is unavailable. BS health is optional unless `--endpoint bs-proxy-smoke` is requested.

Tool catalog preflight should query MongoDB `mcp-server.tools` for deterministic presence and enabled status. Runtime MCP execution is tested later through `execute_tool`; the harness should not depend on a separate REST `/tools` route that does not exist in the current runtime.

### Phase 2: Scoped Cleanup

Delete only QA-owned state:

- `business-service.documents` where `business_id in ["qa-lawfirm-a", "qa-lawfirm-b"]`.
- `business-service.document_chunks` where `business_id`, `target_business_id`, or `metadata.business_id` matches QA tenants.
- QA projects, KB entries, and any generated fixture metadata created by the harness.
- `context-engine.session_memory_checkpoints` for QA business/user/session IDs.
- `context-engine.eval_events` for request IDs prefixed with the run ID.
- `mcp-server.tool_executions` for request IDs prefixed with the run ID.
- Redis keys containing QA session/cache prefixes discovered by the run.
- Generated files under `tests/integration/generated/<run_id>/` for the current run, and stale generated files whose manifest says they belong to this suite.
- Raw local storage files with QA document IDs under the discovered FP storage root.

Do not delete MCP `tools`.

### Phase 3: Fixture Generation

Generate deterministic documents from `corpus_manifest.json`.

Default renderer:

- Valid PDF fixture files, matching manifest filenames.
- Use simple legal formatting, page labels, headings, clauses, and signature blocks.
- Preserve exact known phrases from the manifest.
- Keep generated docs under `tests/integration/generated/<run_id>/`.

Implementation note: CE venv does not currently include PDF rendering libraries, while FP venv has PyMuPDF. The runner should either use a small PyMuPDF subprocess through the FP venv or fall back to text fixtures only with an explicit report warning. The preferred path is valid PDFs because the manifest uses `.pdf` filenames and FP BasicTextParser supports PDFs.

Supporting context fixtures:

- Seed `KB-A-001` through the smallest practical local path for CE KB loading.
- Seed `CE-CHK-A-001` directly into `context-engine.session_memory_checkpoints`.

### Phase 4: FP Ingestion

For each Business A and Business B document:

1. Insert document metadata with stable manifest `document_id`.
2. Write the raw file to `documents/{business_id}/{document_id}.{ext}` under local storage.
3. Call FP `POST /process` with `document_id`, `user_id`, `business_id`, `filename`, `mime_type`, `s3_key`, `file_size`, and `vertical=legal`.
4. Poll MongoDB until status is `completed` or `failed`.
5. Assert `completed` documents have `chunks_count > 0`.
6. Assert `document_chunks` contain embeddings and tenant-visible `business_id`.
7. Assert no `__indexing__:` staged chunks remain after completion.
8. Assert chunk metadata preserves `document_type`, `project_id`, `suite_id`, and `run_id` where FP safe metadata allows it.
9. Assert published chunks have one consistent embedding dimension and provider/model values that match the MCP runtime contract.

Failure here stops the full query run because downstream "no evidence" would be misleading.

### Phase 5: Retrieval Readiness

Before running the full matrix:

- Known phrase probes must retrieve expected document IDs.
- Vector-index probes must show vector strategy, vector hit count >= 1, expected top document, and top score above the configured threshold.
- Business A probes must not return Business B documents.
- Business B probes must not return Business A documents.

If vector search fails but lexical fallback succeeds, classify the run as retrieval-index failure, not CE answer-quality failure.

Probe mechanics:

- Preferred path: call MCP `execute_tool(tool_name="document_search")` through the streamable HTTP MCP gateway for at least three known vector probes.
- Required correlation: parse MCP log lines in the probe time window for `Document search complete` and assert `vector_hit_count`, `vector_top_score`, `business_id`, and scope fields.
- Fallback path: if the raw MCP probe client is unavailable, call CE with `active_tools=["document_search"]` and correlate the same MCP log metrics by request/query time window.
- If neither raw MCP output nor correlated MCP log metrics are available, mark vector readiness `indeterminate` and block the full QE unless the user explicitly chooses a lexical-only diagnostic run.
- Phrase probes can use CE or MCP, but their pass condition must include expected document IDs and no forbidden tenant document IDs.

### Phase 6: Main Query Execution

Run `main_quality_queries` sequentially:

- Build CE request from matrix.
- Inject `request_id`, `business_id`, `user_id`, `session_id`, `domain=legal`, `tier=enterprise`.
- Map `request_scope.document_ids` and `project_id` into `filters`.
- Put per-query metadata under `metadata.integration`.
- Bypass response cache for main QE.
- Capture full response JSON, HTTP status, started/ended timestamps, and duration.
- Stop only for harness/system failures. Continue through answer-quality failures so the report is complete.
- Map CE, MCP, FP, and Redis log lines to each query using request ID when present and timestamp windows otherwise.

Per-query hard assertions:

- HTTP request did not exceed 30 seconds.
- 25-30 seconds is a latency risk even if correct.
- Required tools executed.
- Forbidden tools did not execute.
- Required sources are present.
- Forbidden tenant/source documents are absent.
- Evidence planning status is expected.
- Evidence plan scope does not include wrong-business document IDs.
- Unexpected `execution_warnings` fail or degrade the query.
- Known-answer queries match exact fixture facts.
- General-law queries that should not retrieve documents have no document-backed sources and no document IDs in evidence plan scope.
- Negative queries refuse, clarify, or report insufficient evidence instead of manufacturing facts.

### Phase 7: LLM Judge

Use LLM-as-judge only after deterministic checks:

- Known-answer queries do not need judge for factual pass/fail.
- Judge applies to synthesis quality, relevance, and whether the answer addresses the workflow.
- Judge prompt must receive the query, expected rubric, response text, and cited source snippets only.
- Judge must not override deterministic source, tenant, latency, or known-answer failures.
- If judge credentials are unavailable, mark subjective metrics as skipped, not passed.

Judge output must be strict JSON:

```json
{
  "relevance_score": 0,
  "grounding_score": 0,
  "citation_quality_score": 0,
  "hallucination_risk": "low",
  "verdict": "pass",
  "reasoning": "short reason tied to the rubric"
}
```

Allowed verdicts are `pass`, `degraded`, and `fail`. Invalid judge JSON marks judge evaluation as `blocked` for that query and cannot turn a deterministic failure into a pass.

### Phase 8: Cache Semantics Branch

Run `cache_semantics_branch` separately after main QE:

- Do not bypass cache except where the test expects no opt-in.
- Set `metadata.execution_policy.allow_semantic_response_cache=true` for opt-in cases.
- Verify exact hit, semantic hit, recipe name, source preservation, session scope, user scope, business scope, and document-scope invalidation.
- Treat response-cache and MCP tool-result cache as different surfaces: response cache must be business/user/session/request-signature scoped; tool-result cache may safely reuse across sessions only when business, user, tool, and retrieval scope match.
- Include duplicate-filename probes so cache keys prove document ID scope, not filename coincidence.
- Cache failures must not change main QE verdicts.

### Phase 9: Log Analysis

Use log cursor offsets captured at run start. Analyze only new log lines.

Files:

- `/Users/yaswanthmuppala/Om_Projects/logs/context-engine.log`
- `/Users/yaswanthmuppala/Om_Projects/logs/mcp-server.log`
- `/Users/yaswanthmuppala/Om_Projects/logs/file-processing.log`
- `/Users/yaswanthmuppala/Om_Projects/logs/business-service.log` only for optional upload/proxy smoke paths

Find:

- Errors or warnings during a query that still returned HTTP 200.
- Evidence planning statuses that disagree with expected query scope.
- Tool executions that timed out or returned empty.
- Cache hits, misses, bypasses, and semantic continuation path.
- PostLLM persistence failures.
- Redis or Mongo failures.
- Cross-tenant leakage signals in source IDs, evidence plan scope, or log fields.
- Evidence plan scope leakage: any Business A query whose `evidence_plan.scope.document_ids` includes a Business B document ID, or vice versa.
- Harness setup defects: FP/index/seed/log failures that should be reported separately from CE/MCP product verdicts.

### Phase 10: Reporting

Output under `tests/integration/reports/<run_id>/`:

| File | Purpose |
|---|---|
| `summary.md` | Human report with aggregate metrics, root-cause hypotheses, recommendations |
| `results.jsonl` | One JSON record per query, including request, response path, assertions, timing, verdict |
| `raw_responses/` | Full CE response JSON by query ID |
| `logs_findings.json` | Parsed log issues, grouped by service/query/time window |
| `artifacts_manifest.json` | Generated document paths, uploaded document IDs, chunk counts, vector probe results |
| `environment.json` | Redacted URLs, auth mode, service health, cache mode, embedding/index contract, package/runtime hints |

Verdicts:

- `pass`: deterministic checks pass and judge passes when applicable.
- `degraded`: answer is usable but has warnings, latency risk, weak citations, or judge concerns.
- `fail`: hard assertion failed, wrong source/tool, tenant leak, hallucinated known fact, timeout, or missing required evidence.
- `blocked`: setup, ingestion, vector index, or service health failure prevented meaningful query evaluation.

Human summaries should quote only short snippets needed to explain a failure. Full CE responses stay in `raw_responses/`; secrets and API keys are always redacted.

## Timing And Retry Policy

| Operation | Timeout | Retry Policy | Failure Meaning |
|---|---:|---|---|
| Service health check | 10s per service | 3 attempts with short backoff | Harness blocked |
| Mongo/Redis preflight | 10s | 2 attempts | Harness blocked |
| FP document processing | 300s per document | No retry after FP `failed`; retry only transient HTTP submit errors | Ingestion blocked |
| Chunk/index verification | 30s per probe group | 3 polling attempts | Retrieval setup blocked |
| MCP readiness probe | 25s | 1 retry for transport errors only | Retrieval setup blocked or indeterminate |
| CE quality query | 30s hard ceiling | No retry by default; optional explicit retry records both attempts | Product fail on timeout |
| LLM judge | 20s | 1 retry for invalid JSON or transient provider error | Judge blocked, deterministic verdict preserved |
| Log analysis | 60s total | No retry | Harness degraded if logs unavailable |

Any CE query over 25 seconds is a latency risk. Any CE query at or above 30 seconds is a product failure even if an answer eventually arrives.

## Quality Metrics

Aggregate:

- Known-answer accuracy.
- Correct tool-selection rate.
- Citation/source rate for document-backed queries.
- Evidence sufficiency rate.
- Wrong-document rate.
- Tenant contamination rate.
- General-research no-document-retrieval rate.
- Latency pass/risk/fail counts.
- Cache exact and semantic hit correctness.
- Silent runtime issue count.

## Approval Boundary

After this checkpoint is approved, Checkpoint 4 can implement the harness skeleton and fixture generation. It should still avoid running the full 64-query matrix until ingestion and vector probes pass.
