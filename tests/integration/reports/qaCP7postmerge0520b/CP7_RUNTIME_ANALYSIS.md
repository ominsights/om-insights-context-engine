# CP7 Runtime Log Analysis

- Analysis run: `qaCP7postmerge0520b`
- Source CP6 run: `qaCP6final0520x`
- Verdict: **ready_for_cp8_with_p1_followups**
- Generated: 2026-05-20T21:05:50.157861Z

## Executive Readout

CP7 did not find a new P0 contamination issue. The fixed run is ready for CP8 reporting, but provenance, answer synthesis, memory recall, and timeout visibility remain the main P1 trust risks.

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
| Latency p50 / p90 / p95 / max | 9377.5 / 17310.1 / 19790.65 / 22359 ms |
| Latency >25s / >30s | 0 / 0 |
| Response-cache hits | 1 exact, 3 semantic |
| Provider 429 retries | 13 across 10 query windows |
| Log errors / warnings | 1 / 3 |

## Pipeline Step Findings

### Route Recipe

Status: `solid`

- Observed recipe counts: {'conversational_query': 75, 'conversational_semantic_cache_continuation': 3}.
- No top-level recipe misrouting was detected.

### Cache Interception

Status: `strong`

- Cache branch pass count: 14/14.
- Exact response-cache hits: ['C002']. Semantic response-cache hits: ['C003', 'C008', 'C014'].
- Cache-category log warnings appeared for ['C010']; inspect for false positives versus real cache degradation.
- Query ids to inspect: `C010`

### Context Loading Memory

Status: `mixed`

- Memory/follow-up focused records: 2.
- Current-session and cross-session memory should be judged differently: history-derived focus is not executable document scope unless BS resolves it.
- Memory-related failures: ['Q044', 'Q048'].
- Query ids to inspect: `Q044, Q048`

### Scope Validation Tenant Isolation

Status: `solid`

- Tenant isolation probes passed: 7/7.
- Scope validation rejected out-of-scope ids in ['Q056'].
- No wrong-business source or evidence-plan document id was found in CP6 response artifacts.
- Plan-scope audit is limited by response telemetry: exact scoped document ids may be redacted or absent when explicit scope is empty.

### Evidence Planning

Status: `solid`

- Evidence status distribution: {'not_applicable': 42, 'planned': 27, 'no_evidence_needed': 5, 'scope_required': 4}.
- Blocked tools were surfaced in context_strategy for ['Q042', 'Q044', 'Q045', 'Q050', 'Q051', 'Q052', 'Q055', 'Q056'].

### MCP Tool Selection Execution

Status: `mixed`

- Tool-selection assertion issues: ['Q044'].
- Timeout-related signals appeared for ['Q036'].
- Tool-execution warning/error logs appeared for ['Q036', 'Q056'].
- Query ids to inspect: `Q036, Q044, Q056`

### Retrieval Source Attribution

Status: `needs_attention`

- Source/citation assertion issues: ['Q027', 'Q036', 'Q041'].
- Inline citations are not enough for legal trust unless typed sources carry the provenance.
- Inline-only citation gaps appeared for ['Q041'].
- Query ids to inspect: `Q027, Q036, Q041`

### Answer Grounding Quality

Status: `needs_attention`

- Answer-quality or hallucination assertions failed for ['Q021', 'Q026', 'Q042', 'Q048'].
- Known-answer misses should remain strict; subjective analysis can be judged with a more forgiving but source-aware standard.
- Query ids to inspect: `Q021, Q026, Q042, Q048`

### Latency Runtime Budget

Status: `acceptable`

- Queries above 25s risk budget: none.
- Queries above 30s gateway budget: none.
- Provider 429 retry pressure appeared in 10 query windows: ['C004', 'C005', 'C006', 'C007', 'C008', 'C009', 'C010', 'C011', 'C012', 'C013'].
- Query ids to inspect: `C004, C005, C006, C007, C008, C009, C010, C011, C012, C013`

### PostLLM Persistence

Status: `healthy`

- PostLLM persistence warning/error issue ids: none.
- Successful persistence signals were visible in 71 query windows.

### Observability Trace Contract

Status: `solid`

- Query windows with trace_id unknown: 0.
- Query windows with no matched log lines: none.

## Silent Runtime Issues

- `Q036` FAIL: 1 log issue(s), 0 response warning(s), categories=['tool_execution'], warning_codes=[]
- `Q042` FAIL: 0 log issue(s), 1 response warning(s), categories=[], warning_codes=['KB_REFINEMENT_VALIDATION_FAILED']
- `Q056` PASS: 1 log issue(s), 0 response warning(s), categories=['tool_execution'], warning_codes=[]

## Contamination Checks

- Verdict: `pass`
- Wrong-business source or plan ids: none
- Cache boundary failures: none

## CP8 Readiness

- Ready for CP8: `True`
- Hard blockers: none
- P1 follow-up query ids: ["Q021", "Q026", "Q027", "Q036", "Q041", "Q042", "Q044", "Q048"]
- Recommendation: Proceed to CP8 with P1 follow-ups recorded.
