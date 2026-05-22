# CE/MCP Integration QA Suite

This is the reusable real-behavior harness for Context Engine changes that can
affect MCP tools, retrieval, source attribution, memory, cache, evidence
planning, File Processing ingestion, or runtime degradation.

Do not add one-off live tests when a scenario can be expressed through the
manifest matrix and existing gates.

## Where To Work

| Need | Folder |
|---|---|
| Add a user-facing CE/MCP scenario | `manifests/query_matrix.json` |
| Add documents, tenants, projects, KB, or checkpoints | `manifests/corpus_manifest.json` |
| Validate manifest shape or assertion rules | `manifests/validation.py` |
| Generate deterministic fixture PDFs | `fixture_generation/` |
| Touch live service setup, Mongo/Redis state, FP ingestion, probes, or CE smokes | `live/` |
| Change CP5-CP8 execution flow | `gates/` |
| Change log/result interpretation | `analysis/` |
| Change report writers | `reporting/` |
| Add non-live tests for the harness itself | `regression/` |
| Review historical design notes | `docs/` |

`run.py` is intentionally thin. It parses CLI args, loads manifests, and calls
the named gate. Keep scenario logic out of it.

## Current Scenario Truth

- `manifests/corpus_manifest.json`: 2 tenants, 3 projects, 16 fixture documents,
  supporting KB/session fixtures, vector probes, and CP5 CE smokes.
- `manifests/query_matrix.json`: 64 main quality queries, 15 known-answer IDs,
  and 14 separate cache-branch queries.

The main quality run calls direct CE on `localhost:8000`, bypasses response cache
or uses unique sessions, and injects concrete `user_id` values. Tier 2
session-semantic cache tests live only in `cache_semantics_branch`.

## Non-Mutating Checks

```bash
python3 -m tests.integration.run --validate-only
python3 -m tests.integration.run --phase cleanup-plan --print-json
python3 -m tests.integration.run --phase fixtures --dry-run
pytest tests/integration/regression -q
```

## Live Gates

Full live suite:

```bash
python3 -m tests.integration.run --execute-live --run-id qa-full-local
```

The default `all` phase requires `--execute-live`. It runs CP5, then CP6.

CP5 setup gate:

```bash
python3 -m tests.integration.run --phase cp5 --execute-live --run-id qa-cp5-local
```

CP5 mutates only scoped QA fixture state, pushes fixture PDFs through File
Processing, verifies chunks/embeddings/vector-index readiness, runs vector
probes, and runs a small forced CE to MCP `document_search` smoke set.

CP6 live query matrix:

```bash
python3 -m tests.integration.run --phase cp6 --execute-live --run-id qa-cp6-local
```

CP6 assumes CP5 has produced a healthy fixture corpus. It runs the query matrix,
captures response JSON and per-request logs, and writes `responses.jsonl`,
`log_findings.json`, and `observations.md` under `reports/{run_id}`.

CP7 runtime analysis:

```bash
python3 -m tests.integration.run --phase cp7 --source-run-id qa-cp6-local --run-id qa-cp7-local
```

CP7 is non-mutating. It groups runtime findings by pipeline step, checks
contamination and cache-boundary signals, and writes `cp7_runtime_findings.json`
plus `CP7_RUNTIME_ANALYSIS.md`.

CP8 final report:

```bash
python3 -m tests.integration.run --phase cp8 --source-run-id qa-cp7-local --run-id qa-cp8-local
```

CP8 is non-mutating. It reads a completed CP7 report directory and writes the
final production-readiness report plus `YASH_HUMAN_FOR_REVIEW.md`.
