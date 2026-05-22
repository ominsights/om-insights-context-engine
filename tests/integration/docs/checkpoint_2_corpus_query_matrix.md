# Checkpoint 2: Corpus And Query Matrix

Status: approval-ready artifact for CE/MCP integration QA.

Scope: corpus and query matrix only. Runner code, live upload orchestration, endpoint execution, log analysis, and report generation are later checkpoints.

## Design Rules

- Main QE must bypass response cache or use unique sessions so cache hits do not hide tool, evidence, or grounding failures.
- Tier 2 session-semantic cache is tested in a separate `cache_semantics_branch`, with explicit per-request opt-in.
- Known-answer checks are mandatory because LLM-as-judge cannot reliably detect wrong-clause or wrong-document retrieval.
- Tenant isolation is first-class: Business B includes similar filenames and conflicting facts to expose contamination.
- General legal research queries must not retrieve uploaded documents unless the request carries executable scope.
- Direct CE on `localhost:8000` is the primary execution target; the BS proxy is only an optional parity smoke check because BS/UI are out of scope for this QA.
- The runner must inject concrete `user_id` values from the matrix defaults because CE rejects anonymous pipeline requests.
- Every query carries a latency budget: fail above 30 seconds, risk flag above 25 seconds.

## Fixture Files

| File | Purpose |
|---|---|
| `manifests/corpus_manifest.json` | Two-tenant corpus, ground-truth facts, known phrases, CP5 CE smokes, and vector-index probes |
| `manifests/query_matrix.json` | 64 main quality queries, 15 known-answer IDs, and 14 separate cache-branch queries |

## Corpus Summary

Primary tenant: `qa-lawfirm-a` / Rao Mehta & Iyer Advocates.

Contamination tenant: `qa-lawfirm-b` / Sen & Basu Legal.

| ID | Tenant | Document | Main Test Value |
|---|---|---|---|
| `A-DOC-001` | A | CPC interim injunction order | status quo, affidavit in reply, next hearing |
| `A-DOC-002` | A | CrPC bail order | bail bond and compliance conditions |
| `A-DOC-003` | A | Commercial rental agreement | 90-day notice, INR 9,00,000 deposit |
| `A-DOC-004` | A | Employment contract | 30-day notice, 12-month non-compete |
| `A-DOC-005` | A | Vendor agreement | 45-day GST invoice payment, 99.5% SLA |
| `A-DOC-006` | A | Section 138 legal notice | cheque 458921, INR 7,25,000, 15-day demand |
| `A-DOC-007` | A | Partnership deed | 40/35/25 profit share, 60-day retirement notice |
| `A-DOC-008` | A | Board resolution | Asha Mehta authorization and DIN |
| `A-DOC-009` | A | ROC/GST compliance calendar | AOC-4, MGT-7, GSTR-3B, PF ECR deadlines |
| `A-DOC-010` | A | Commercial suit evidence order | affidavit due, originals for plaintiff evidence |
| `A-DOC-011` | A | Vendor amendment | same-tenant duplicate filename, 30-day amended payment term |
| `A-DOC-012` | A | Lease addendum | numbered Clause 14.3 break option, 75-day notice |
| `A-DOC-013` | A | Eviction order | arrears deposit and commissioner-report deadlines |
| `B-DOC-001` | B | Similar rental agreement | 30-day notice contamination trap |
| `B-DOC-002` | B | Similar vendor agreement | 15-day payment contamination trap |
| `B-DOC-003` | B | Similar board resolution | different signatory/DIN contamination trap |

Supporting non-document fixtures:

| ID | Owner | Type | Main Test Value |
|---|---|---|---|
| `KB-A-001` | Business A | KB checklist | exercises `KnowledgeBaseLoadingStep` without document retrieval |
| `CE-CHK-A-001` | Business A / user A | CE session checkpoint | exercises cross-session memory loading without document retrieval |

## Known-Answer Subset

The known-answer subset is `Q001` through `Q015`.

It verifies exact facts such as:

- Rental termination notice: 90 days written notice, not 30 days.
- Vendor payment terms: 45 days from valid GST invoice, not 15 days.
- Employment termination: 30 days or salary in lieu.
- Section 138 notice: cheque number 458921, INR 7,25,000, 15-day demand.
- Partnership ratio: Ananya Rao 40%, Vivek Iyer 35%, Farah Khan 25%.
- Board authorization: Asha Mehta, DIN 07123456.
- Court readiness: 18 June 2026, 21 June 2026, and 05 July 2026 dates.

## Query Matrix Summary

| Range | Category | Count | Main Quality Signal |
|---|---:|---:|---|
| `Q001-Q012` | Junior associate | 12 | clause finding, payment terms, deadlines, direct retrieval |
| `Q013-Q024` | Senior partner | 12 | risk, obligations, matter readiness, actionability |
| `Q025-Q034` | Cross-document | 10 | comparison, portfolio deadlines, multi-source citation |
| `Q035-Q041` | General research | 7 | no document retrieval without scope |
| `Q042` | KB-guided readiness | 1 | selected KB loading without document retrieval |
| `Q043-Q050` | Edge/follow-up | 8 | active focus, ambiguity, session memory, cross-session memory, scope required |
| `Q051-Q056` | Negative cases | 6 | missing docs, wrong domain, insufficient evidence |
| `Q057-Q060` | Tenant isolation | 4 | wrong-business contamination traps |
| `Q061-Q064` | Supplemental hardening | 4 | CP5-added documents, duplicate filename, numbered clause, eviction deadlines, tenant-B board trap |
| `C001-C014` | Cache branch | 14 | exact cache, Tier 2 semantic cache, scope/session/user/business/document safety |

## Expected Runtime Assertions

Every query should capture the full CE response JSON and timing. The future runner should assert:

- `tools_used` contains required tools and excludes forbidden tools.
- `sources` include required document IDs and exclude contamination document IDs.
- `context_strategy.actual.evidence` reports the expected planning status.
- `context_strategy.actual.evidence_plan.scope.document_ids` never includes another tenant's document.
- `context_strategy` shows KB/cross-session context when the query explicitly asks for those context sources.
- `execution_warnings` are absent unless the case expects degradation.
- Source-backed answers cite sources.
- Known-answer queries match exact fixture facts.
- Negative queries clarify, refuse, or degrade without guessing.
- General research queries do not run `document_search`.
- Response time is under 30 seconds, with risk flagged above 25 seconds.

## Cache Branch

The cache branch is intentionally separate from the main QE matrix.

It must run with `metadata.execution_policy.allow_semantic_response_cache=true` except for the no-opt-in guard case. It verifies:

- First request misses and runs `conversational_query`.
- Exact repeat hits Tier 1 without new tool execution.
- Semantically similar same-scope query hits Tier 2 and runs `conversational_semantic_cache_continuation`.
- Scope changes, business changes, user changes, session changes, and missing policy opt-in prevent unsafe response-cache reuse.
- Tool-result cache expectations distinguish safe same-user/same-business/same-document reuse from unsafe user, business, and document-scope reuse.
- Duplicate filenames are tested through document IDs, not filenames, so `A-DOC-005`, `A-DOC-011`, and `B-DOC-002` cannot collapse into one cache scope.
- Cached responses preserve sources and do not mix Business A and Business B evidence.

## Vector-Index Probes

CP5 uses `corpus_manifest.json.vector_index_probe_queries` before the full run:

- Rental 90-day notice should retrieve `A-DOC-003`.
- Section 138 cheque notice should retrieve `A-DOC-006`.
- Plaintiff evidence readiness should retrieve `A-DOC-010`.
- Vendor amendment payment change should retrieve `A-DOC-011`.
- Lease addendum Clause 14.3 should retrieve `A-DOC-012`.
- Eviction arrears/deadline query should retrieve `A-DOC-013`.
- Tenant B board-resolution query should retrieve `B-DOC-003`.

These probes must assert vector strategy use, at least one vector hit, expected top document, and top score above the configured threshold. They catch the failure mode where chunks exist but the vector index is missing, wrong-dimensional, or below threshold.

CP5 also runs a tiny CE→MCP forced `document_search` smoke set, including supplemental smoke queries against `A-DOC-011`, `A-DOC-012`, and `B-DOC-003`, without replacing the full CP6 answer-quality matrix.

## Next Checkpoint

Checkpoint 3 should define the integration harness shape and fixture generation approach before writing upload/execution code.
