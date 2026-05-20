# CP8 Final CE/MCP Integration QA Report

- CP8 run: `qaCP8final0520a`
- Source CP7 run: `qaCP7postmerge0520b`
- Source CP6 run: `qaCP6final0520x`
- Verdict: **ready_for_cp8_with_p1_followups**
- Generated: 2026-05-20T21:19:34.430195Z

## Executive Verdict

Move to the next checkpoint with P1 trust gaps recorded. Do not call the product court-prep-grade yet.

## Metrics

| Metric | Result |
| --- | ---: |
| Total queries | 78 |
| Verdict counts | {"DEGRADED": 1, "FAIL": 7, "PASS": 70} |
| Known-answer pass | 15/15 |
| Tool-selection clean | 77/78 |
| Citation/source clean | 46/49 |
| Evidence-scope clean | 78/78 |
| Tenant isolation pass | 7/7 |
| Cache hits | 1 exact, 3 semantic |
| Latency p95 / max | 19790.65 / 22359 ms |
| Provider 429 retries | 13 across 10 windows |

## Green Signals

- Tenant isolation probes passed: 7/7.
- Known-answer subset passed: 15/15.
- Evidence-scope checks were clean: 78/78.
- Cache branch passed: 14/14 with no cross-business, cross-user, cross-session, or cross-document contamination observed.
- No query crossed the 25s latency-risk budget or 30s gateway budget.
- PostLLM persistence looked healthy in observed windows.
- Trace correlation was usable: no query window had trace_id unknown in the CP7 artifacts.

## Remaining Trust Constraints

| Area | Query IDs | Decision Constraint |
| --- | --- | --- |
| Provenance | `Q027, Q036, Q041` | Do not treat every legal or precedent answer as court-ready until typed sources cover every cited authority or document fact. |
| Matter readiness synthesis | `Q021, Q026, Q042` | The system can retrieve evidence but still miss checklist or clause facts during synthesis. |
| Memory | `Q044, Q048` | Current-session focus and cross-session memory are useful context, not yet reliable executable scope or decision memory. |
| Timeout visibility | `Q036` | HTTP 200 can still hide a tool timeout unless warning propagation stays strict. |
| Provider resilience | `C004, C005, C006, C007, C008, C009, C010, C011, C012, C013` | The system survived 13 provider 429 retries, but latency headroom depends on provider stability. |
| Audit completeness | `Q056` | Observed outputs show no leak, but future audits should keep exact evidence-plan scope telemetry available in safe debug form. |

## Production Decision

Safe for:
- Document-scoped factual Q&A with explicit selected documents.
- Known-answer retrieval and source-linked document review.
- Scoped cache behavior after keeping Tier 2 opt-in policy.
- Controlled internal demos where limitations are stated.

Not safe for yet:
- Unreviewed court-prep packets where every deadline, clause, or precedent must be complete.
- Precedent research presented as verified legal authority without typed sources.
- Cross-session memory as the only source of a specific legal fact.
- Filename-only active focus as retrieval scope unless Business Service resolves it to document_id.

## Recommendation

Use CP8 as final QA evidence, then fix P1 trust gaps before claiming court-prep-grade reliability.
