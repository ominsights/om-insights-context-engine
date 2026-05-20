# CE/MCP Integration QA Suite

This directory contains the end-to-end CE/MCP integration suite artifacts.

Checkpoint 2 defines the approved corpus and query matrix only. Runner code,
File Processing upload orchestration, live endpoint execution, log analysis, and
report generation are later checkpoints.

Primary files:

- `CHECKPOINT_2_CORPUS_QUERY_MATRIX.md` - human review surface.
- `CHECKPOINT_3_HARNESS_DESIGN.md` - one-command harness design and phase gates.
- `CHECKPOINT_4_HARNESS_SKELETON.md` - implemented CP4 skeleton and fixture generation notes.
- `fixtures/corpus_manifest.json` - tenant/document fixture contract.
- `fixtures/query_matrix.json` - executable query/assertion matrix contract.

The main quality run must call direct CE on `localhost:8000` first, bypass
response cache or use unique sessions, and inject concrete `user_id` values.
Tier 2 session-semantic cache tests live in a separate `cache_semantics_branch`
section inside `fixtures/query_matrix.json`.

Local validation and fixture commands:

```bash
python3 -m tests.integration.run --validate-only
python3 -m tests.integration.run --phase cleanup-plan --print-json
python3 -m tests.integration.run --phase fixtures --dry-run
python3 -m tests.integration.run --phase fixtures --run-id qa-local-fixtures
```

Full live suite:

```bash
python3 -m tests.integration.run --execute-live --run-id qa-full-local
```

The default `all` phase requires `--execute-live`; it runs the CP5 clean/seed/FP
ingestion/vector-readiness gate and then the CP6 live CE query matrix. Use
`--phase cp5` or `--phase cp6` only when you intentionally want to resume a
specific checkpoint.

CP5 live setup gate:

```bash
python3 -m tests.integration.run --phase cp5 --execute-live --run-id qa-cp5-local
```

CP5 mutates only scoped QA fixture state, pushes the fixture PDFs through File
Processing, verifies chunks/embeddings/vector index readiness, runs direct vector
probes, and runs a small forced CE to MCP `document_search` smoke set.

CP6 live query execution:

```bash
python3 -m tests.integration.run --phase cp6 --execute-live --run-id qa-cp6-local
```

CP6 assumes CP5 has already produced a healthy fixture corpus. It runs the full
query matrix sequentially, captures response JSON and per-request logs, and
writes `responses.jsonl`, `log_findings.json`, and `observations.md` under the
run report directory.
