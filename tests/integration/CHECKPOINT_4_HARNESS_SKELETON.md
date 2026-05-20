# Checkpoint 4: Harness Skeleton And Fixture Generation

Status: implemented skeleton. This checkpoint does not ingest documents, call FP, run retrieval probes, or execute the 64-query matrix.

## Implemented

| File | Purpose |
|---|---|
| `config.py` | Run ID and path defaults. |
| `models.py` | Validation and fixture-generation result models. |
| `manifest_io.py` | JSON manifest loading. |
| `validation.py` | Corpus/query matrix validation with explicit intentional negative-scope exception for `Q056`. |
| `state.py` | Non-mutating scoped cleanup-plan builder. It creates the exact Mongo/Redis/file filters CP5 will execute later, but CP4 does not connect to MongoDB/Redis or delete anything. |
| `fixture_generation.py` | Deterministic pure-Python PDF fixture generation. |
| `run.py` | CLI entrypoint for validate, cleanup-plan, fixture generation, and dry-run modes. |

## Commands

```bash
python3 -m tests.integration.run --validate-only
python3 -m tests.integration.run --phase cleanup-plan --print-json
python3 -m tests.integration.run --phase fixtures --dry-run
python3 -m tests.integration.run --phase fixtures --run-id qa-local-fixtures
```

Generated files are written under `tests/integration/generated/<run_id>/` and are ignored by git.

## Guardrails

- The validator uses executable JSON keys, not the human summary wording.
- `Q056` is the only allowed cross-business scoped document mismatch because it intentionally tests malicious/wrong-business scope handling.
- The skeleton prepares cleanup filters but does not connect to MongoDB or Redis.
- `--print-json` emits one parseable JSON object so CP5 can call the harness from scripts.
- `run_id`, document IDs, business IDs, and generated filenames are path-safe before they become request IDs or filesystem paths.
- The fixture generator creates valid PDFs without external dependencies.
- Full QE remains blocked until CP5 implements preflight, scoped cleanup execution, ingestion, and retrieval/vector probes.
