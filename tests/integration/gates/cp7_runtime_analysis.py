"""Checkpoint 7 runtime analysis over CP6 execution artifacts."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import median
from typing import Any

from tests.integration.runtime.harness_config import IntegrationConfig


CP7_SCHEMA_VERSION = "cp7_runtime_analysis.v1"
LATENCY_RISK_MS = 25_000
LATENCY_FAIL_MS = 30_000
PIPELINE_STEPS = (
    "route_recipe",
    "cache_interception",
    "context_loading_memory",
    "scope_validation_tenant_isolation",
    "evidence_planning",
    "mcp_tool_selection_execution",
    "retrieval_source_attribution",
    "answer_grounding_quality",
    "latency_runtime_budget",
    "postllm_persistence",
    "observability_trace_contract",
)
EXPECTED_CONTROL_FLOW_WARNING_CODES = {
    "CACHE_BYPASSED",
    "EVIDENCE_SCOPE_REQUIRED",
    "EVIDENCE_SCOPE_VALIDATION_UNAVAILABLE",
    "EVIDENCE_INSUFFICIENT",
    "INVALID_EVIDENCE_SCOPE",
    "OPTIONAL_EVIDENCE_SCOPE_ABSENT",
    "SCOPE_REQUIRED",
}


def run_cp7_runtime_analysis(
    *,
    config: IntegrationConfig,
    corpus: dict[str, Any],
    query_matrix: dict[str, Any],
    source_run_id: str,
) -> dict[str, Any]:
    """Analyze CP6 artifacts and write CP7 runtime findings."""

    source_report_dir = config.reports_root / source_run_id
    responses_path = source_report_dir / "responses.jsonl"
    if not responses_path.exists():
        raise ValueError(f"CP7 source responses not found: {responses_path}")

    report_dir = config.run_report_dir
    report_dir.mkdir(parents=True, exist_ok=True)
    records = _load_response_records(responses_path)
    query_by_id = _query_lookup(query_matrix)
    corpus_business_by_doc = _doc_business_lookup(corpus)
    cp6_log_findings = _load_optional_json(source_report_dir / "log_findings.json")

    findings = {
        "schema_version": CP7_SCHEMA_VERSION,
        "run_id": config.run_id,
        "source_run_id": source_run_id,
        "source_report_dir": str(source_report_dir),
        "generated_at": _now_iso(),
        "verdict": _cp7_verdict(records),
        "metrics": _metrics(records=records, query_by_id=query_by_id),
        "pipeline_findings": _pipeline_findings(
            records=records,
            query_by_id=query_by_id,
            corpus_business_by_doc=corpus_business_by_doc,
        ),
        "silent_runtime_issues": _silent_runtime_issues(records),
        "contamination_checks": _contamination_checks(
            records=records,
            query_by_id=query_by_id,
            corpus_business_by_doc=corpus_business_by_doc,
        ),
        "log_anomalies_by_category": _log_anomalies_by_category(records),
        "cp6_log_findings_summary": _cp6_log_findings_summary(cp6_log_findings),
        "cp8_readiness": _cp8_readiness(records),
    }

    json_path = report_dir / "cp7_runtime_findings.json"
    md_path = report_dir / "CP7_RUNTIME_ANALYSIS.md"
    _write_json(json_path, findings)
    md_path.write_text(_markdown(findings), encoding="utf-8")
    return {
        "run_id": config.run_id,
        "phase": "cp7",
        "source_run_id": source_run_id,
        "verdict": findings["verdict"],
        "reports": {
            "json": str(json_path),
            "markdown": str(md_path),
        },
        "metrics": findings["metrics"],
    }


def _load_response_records(path: Path) -> list[dict[str, Any]]:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        raise ValueError(f"CP7 source responses were empty: {path}")
    return records


def _query_lookup(query_matrix: dict[str, Any]) -> dict[str, dict[str, Any]]:
    queries: dict[str, dict[str, Any]] = {}
    for group in ("main_quality_queries", "cache_semantics_branch"):
        for query in query_matrix.get(group) or []:
            if isinstance(query, dict) and query.get("id"):
                queries[str(query["id"])] = query
    return queries


def _doc_business_lookup(corpus: dict[str, Any]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for business in corpus.get("businesses") or []:
        business_id = business.get("business_id")
        for document in business.get("documents") or []:
            doc_id = document.get("document_id")
            if business_id and doc_id:
                mapping[str(doc_id)] = str(business_id)
    return mapping


def _metrics(*, records: list[dict[str, Any]], query_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    verdict_counts = Counter(str(record.get("verdict") or "UNKNOWN") for record in records)
    latencies = sorted(_duration_ms(record) for record in records)
    known_answer_records = [record for record in records if record.get("assertion_profile") == "known_doc_fact"]
    source_required_records = [record for record in records if _sources_required(query_by_id.get(str(record.get("query_id"))) or {})]
    tenant_records = _tenant_records(records)
    recipe_counts = Counter(_recipe_name(record) or "missing" for record in records)
    evidence_counts = Counter(_evidence_status(record) or "missing" for record in records)
    exact_cache_hits = sum(1 for record in records if _cache_hit(record, "exact"))
    semantic_cache_hits = sum(1 for record in records if _cache_hit(record, "semantic"))

    return {
        "total_queries": len(records),
        "verdict_counts": dict(verdict_counts),
        "pass_rate_pct": round(100 * verdict_counts.get("PASS", 0) / max(len(records), 1), 1),
        "known_answer_pass": _count_passes(known_answer_records),
        "known_answer_total": len(known_answer_records),
        "tool_selection_clean": _count_without_check_categories(records, {"tool_selection"}),
        "tool_selection_total": len(records),
        "citation_source_clean": _count_without_check_categories(
            source_required_records,
            {"sources", "citations"},
        ),
        "citation_source_required": len(source_required_records),
        "evidence_scope_clean": _count_without_check_categories(records, {"evidence_scope"}),
        "evidence_scope_total": len(records),
        "tenant_isolation_pass": _count_passes(tenant_records),
        "tenant_isolation_total": len(tenant_records),
        "latency_p50_ms": _percentile(latencies, 50),
        "latency_p90_ms": _percentile(latencies, 90),
        "latency_p95_ms": _percentile(latencies, 95),
        "latency_max_ms": max(latencies) if latencies else 0,
        "latency_over_25000_count": sum(1 for value in latencies if value > LATENCY_RISK_MS),
        "latency_over_30000_count": sum(1 for value in latencies if value > LATENCY_FAIL_MS),
        "response_cache_exact_hits": exact_cache_hits,
        "response_cache_semantic_hits": semantic_cache_hits,
        "tool_cache_exact_hits_observed": sum(
            1 for record in records if ((record.get("log_analysis") or {}).get("cached_tool_line_count") or 0) > 0
        ),
        "provider_429_retry_count": sum(_provider_429_count(record) for record in records),
        "query_windows_with_429": sum(1 for record in records if _provider_429_count(record) > 0),
        "log_error_count": sum(1 for record in records for issue in _log_issues(record) if issue.get("severity") == "error"),
        "log_warning_count": sum(1 for record in records for issue in _log_issues(record) if issue.get("severity") == "warning"),
        "recipe_counts": dict(recipe_counts),
        "evidence_status_counts": dict(evidence_counts),
    }


def _pipeline_findings(
    *,
    records: list[dict[str, Any]],
    query_by_id: dict[str, dict[str, Any]],
    corpus_business_by_doc: dict[str, str],
) -> dict[str, dict[str, Any]]:
    return {
        "route_recipe": _route_recipe_findings(records),
        "cache_interception": _cache_findings(records),
        "context_loading_memory": _memory_findings(records),
        "scope_validation_tenant_isolation": _scope_findings(
            records=records,
            query_by_id=query_by_id,
            corpus_business_by_doc=corpus_business_by_doc,
        ),
        "evidence_planning": _evidence_findings(records),
        "mcp_tool_selection_execution": _tool_findings(records),
        "retrieval_source_attribution": _source_findings(records),
        "answer_grounding_quality": _answer_quality_findings(records),
        "latency_runtime_budget": _latency_findings(records),
        "postllm_persistence": _persistence_findings(records),
        "observability_trace_contract": _observability_findings(records),
    }


def _route_recipe_findings(records: list[dict[str, Any]]) -> dict[str, Any]:
    recipe_counts = Counter(_recipe_name(record) or "missing" for record in records)
    missing = [record["query_id"] for record in records if not _recipe_name(record)]
    unexpected = [
        record["query_id"]
        for record in records
        if _recipe_name(record) not in {"conversational_query", "conversational_semantic_cache_continuation"}
    ]
    return _step_result(
        status="solid" if not missing and not unexpected else "needs_attention",
        notes=[
            f"Observed recipe counts: {dict(recipe_counts)}.",
            "No top-level recipe misrouting was detected." if not unexpected else f"Unexpected recipes appeared for {unexpected}.",
        ],
        records=missing + unexpected,
    )


def _cache_findings(records: list[dict[str, Any]]) -> dict[str, Any]:
    cache_records = [record for record in records if record.get("branch") == "cache"]
    failed = [record["query_id"] for record in cache_records if record.get("verdict") != "PASS"]
    semantic_hits = [record["query_id"] for record in cache_records if _cache_hit(record, "semantic")]
    exact_hits = [record["query_id"] for record in cache_records if _cache_hit(record, "exact")]
    warning_ids = _ids_with_log_category(cache_records, "cache")
    notes = [
        f"Cache branch pass count: {_count_passes(cache_records)}/{len(cache_records)}.",
        f"Exact response-cache hits: {exact_hits or 'none'}. Semantic response-cache hits: {semantic_hits or 'none'}.",
    ]
    if warning_ids:
        notes.append(f"Cache-category log warnings appeared for {warning_ids}; inspect for false positives versus real cache degradation.")
    return _step_result(
        status="strong" if not failed else "needs_attention",
        notes=notes,
        records=failed + warning_ids,
    )


def _memory_findings(records: list[dict[str, Any]]) -> dict[str, Any]:
    memory_records = [
        record
        for record in records
        if record.get("assertion_profile") == "cross_session_memory"
        or _query_type(record) == "follow_up"
        or (_actual(record).get("cross_session_loaded") is True)
    ]
    failed = [record["query_id"] for record in memory_records if record.get("verdict") != "PASS"]
    notes = [
        f"Memory/follow-up focused records: {len(memory_records)}.",
        "Current-session and cross-session memory should be judged differently: history-derived focus is not executable document scope unless BS resolves it.",
    ]
    if failed:
        notes.append(f"Memory-related failures: {failed}.")
    return _step_result(
        status="mixed" if failed else "solid",
        notes=notes,
        records=failed,
    )


def _scope_findings(
    *,
    records: list[dict[str, Any]],
    query_by_id: dict[str, dict[str, Any]],
    corpus_business_by_doc: dict[str, str],
) -> dict[str, Any]:
    tenant_records = _tenant_records(records)
    leaks = _scope_or_source_leaks(records, query_by_id, corpus_business_by_doc)
    rejected = [
        record["query_id"]
        for record in records
        if (_actual(record).get("scope_rejected_document_count") or 0) > 0
    ]
    notes = [
        f"Tenant isolation probes passed: {_count_passes(tenant_records)}/{len(tenant_records)}.",
        f"Scope validation rejected out-of-scope ids in {rejected or 'no query'}." if rejected else "No scope rejection was needed outside normal probes.",
    ]
    if leaks:
        notes.append(f"Potential scope/source leakage was detected: {leaks}.")
    else:
        notes.append("No wrong-business source or evidence-plan document id was found in CP6 response artifacts.")
    notes.append(
        "Plan-scope audit is limited by response telemetry: exact scoped document ids may be redacted or absent when explicit scope is empty."
    )
    return _step_result(
        status="solid" if not leaks else "security_blocker",
        notes=notes,
        records=[item["query_id"] for item in leaks],
    )


def _evidence_findings(records: list[dict[str, Any]]) -> dict[str, Any]:
    evidence_failures = _ids_with_check_categories(records, {"evidence_planning", "evidence_scope"})
    blocked_tool_ids = [
        record["query_id"]
        for record in records
        if (_actual(record).get("blocked_tools") or [])
    ]
    status_counts = Counter(_evidence_status(record) or "missing" for record in records)
    notes = [
        f"Evidence status distribution: {dict(status_counts)}.",
        f"Blocked tools were surfaced in context_strategy for {blocked_tool_ids or 'no query'}.",
    ]
    if evidence_failures:
        notes.append(f"Evidence-planning assertion failures: {evidence_failures}.")
    return _step_result(
        status="solid" if not evidence_failures else "needs_attention",
        notes=notes,
        records=evidence_failures,
    )


def _tool_findings(records: list[dict[str, Any]]) -> dict[str, Any]:
    tool_selection_ids = _ids_with_check_categories(records, {"tool_selection"})
    timeout_ids = [
        record["query_id"]
        for record in records
        if _timeout_signal(record)
    ]
    tool_log_ids = _ids_with_log_category(records, "tool_execution")
    notes = [
        f"Tool-selection assertion issues: {tool_selection_ids or 'none'}.",
        f"Timeout-related signals appeared for {timeout_ids or 'none'}.",
    ]
    if tool_log_ids:
        notes.append(f"Tool-execution warning/error logs appeared for {tool_log_ids}.")
    return _step_result(
        status="mixed" if tool_selection_ids or timeout_ids else "solid",
        notes=notes,
        records=sorted(set(tool_selection_ids + timeout_ids + tool_log_ids)),
    )


def _source_findings(records: list[dict[str, Any]]) -> dict[str, Any]:
    source_ids = _ids_with_check_categories(records, {"sources", "citations"})
    empty_typed_source_ids = [
        record["query_id"]
        for record in records
        if "typed response sources were empty" in " ".join(_check_messages(record)).lower()
    ]
    notes = [
        f"Source/citation assertion issues: {source_ids or 'none'}.",
        "Inline citations are not enough for legal trust unless typed sources carry the provenance.",
    ]
    if empty_typed_source_ids:
        notes.append(f"Inline-only citation gaps appeared for {empty_typed_source_ids}.")
    return _step_result(
        status="needs_attention" if source_ids else "solid",
        notes=notes,
        records=source_ids,
    )


def _answer_quality_findings(records: list[dict[str, Any]]) -> dict[str, Any]:
    answer_ids = _ids_with_check_categories(records, {"answer_quality", "hallucination_or_contamination", "hallucination_or_scope"})
    notes = [
        f"Answer-quality or hallucination assertions failed for {answer_ids or 'none'}.",
        "Known-answer misses should remain strict; subjective analysis can be judged with a more forgiving but source-aware standard.",
    ]
    return _step_result(
        status="needs_attention" if answer_ids else "solid",
        notes=notes,
        records=answer_ids,
    )


def _latency_findings(records: list[dict[str, Any]]) -> dict[str, Any]:
    risk = [record["query_id"] for record in records if _duration_ms(record) > LATENCY_RISK_MS]
    failed = [record["query_id"] for record in records if _duration_ms(record) > LATENCY_FAIL_MS]
    retry_ids = [record["query_id"] for record in records if _provider_429_count(record) > 0]
    notes = [
        f"Queries above 25s risk budget: {risk or 'none'}.",
        f"Queries above 30s gateway budget: {failed or 'none'}.",
    ]
    if retry_ids:
        notes.append(f"Provider 429 retry pressure appeared in {len(retry_ids)} query windows: {retry_ids[:12]}.")
    return _step_result(
        status="acceptable" if not failed and not risk else "latency_risk",
        notes=notes,
        records=sorted(set(risk + failed + retry_ids)),
    )


def _persistence_findings(records: list[dict[str, Any]]) -> dict[str, Any]:
    issue_ids = _ids_with_log_category(records, "postllm_persistence")
    success_ids = [
        record["query_id"]
        for record in records
        if _record_has_text(record, ("Turn persistence completed successfully", "post_turn_hooks_failed\": 0"))
    ]
    notes = [
        f"PostLLM persistence warning/error issue ids: {issue_ids or 'none'}.",
        f"Successful persistence signals were visible in {len(success_ids)} query windows.",
    ]
    return _step_result(
        status="healthy" if not issue_ids else "needs_attention",
        notes=notes,
        records=issue_ids,
    )


def _observability_findings(records: list[dict[str, Any]]) -> dict[str, Any]:
    unknown_trace_ids = [
        record["query_id"]
        for record in records
        if _record_has_text(record, ('"trace_id": "unknown"', "trace_id=unknown"))
    ]
    low_match_ids = [
        record["query_id"]
        for record in records
        if ((record.get("log_analysis") or {}).get("matched_line_count") or 0) == 0
    ]
    notes = [
        f"Query windows with trace_id unknown: {len(unknown_trace_ids)}.",
        f"Query windows with no matched log lines: {low_match_ids or 'none'}.",
    ]
    if unknown_trace_ids:
        notes.append("Request id saved this audit, but production trace correlation should not rely on fallback matching.")
    return _step_result(
        status="needs_attention" if unknown_trace_ids or low_match_ids else "solid",
        notes=notes,
        records=sorted(set(unknown_trace_ids + low_match_ids))[:25],
    )


def _silent_runtime_issues(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    for record in records:
        if record.get("http_status_code") != 200:
            continue
        log_issues = _silent_log_issues(record)
        warnings = _degrading_execution_warnings(record)
        if log_issues or warnings:
            issues.append(
                {
                    "query_id": record.get("query_id"),
                    "verdict": record.get("verdict"),
                    "log_issue_count": len(log_issues),
                    "execution_warning_count": len(warnings),
                    "log_categories": sorted({issue.get("category") or "unknown" for issue in log_issues}),
                    "warning_codes": [
                        warning.get("code")
                        for warning in warnings
                        if isinstance(warning, dict) and warning.get("code")
                    ],
                }
            )
    return issues


def _contamination_checks(
    *,
    records: list[dict[str, Any]],
    query_by_id: dict[str, dict[str, Any]],
    corpus_business_by_doc: dict[str, str],
) -> dict[str, Any]:
    leaks = _scope_or_source_leaks(records, query_by_id, corpus_business_by_doc)
    tenant_records = _tenant_records(records)
    cache_cross_boundary = [
        record["query_id"]
        for record in records
        if record.get("branch") == "cache" and _ids_with_check_categories([record], {"cache"})
    ]
    return {
        "tenant_probe_ids": [record["query_id"] for record in tenant_records],
        "tenant_probe_pass_count": _count_passes(tenant_records),
        "tenant_probe_total": len(tenant_records),
        "wrong_business_source_or_plan_ids": leaks,
        "cache_boundary_failures": cache_cross_boundary,
        "verdict": "pass" if not leaks and not cache_cross_boundary else "fail",
    }


def _log_anomalies_by_category(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        for issue in _log_issues(record):
            category = issue.get("category") or "uncategorized"
            grouped[category].append(
                {
                    "query_id": record.get("query_id"),
                    "branch": record.get("branch"),
                    "service": issue.get("service"),
                    "severity": issue.get("severity"),
                    "line": str(issue.get("line") or "")[-1200:],
                }
            )
    return {key: value for key, value in sorted(grouped.items())}


def _cp6_log_findings_summary(cp6_log_findings: dict[str, Any]) -> dict[str, Any]:
    categories = cp6_log_findings.get("categories") if isinstance(cp6_log_findings, dict) else {}
    return {
        "severity_counts": cp6_log_findings.get("severity_counts", {}) if isinstance(cp6_log_findings, dict) else {},
        "category_counts": {key: len(value or []) for key, value in (categories or {}).items()},
    }


def _cp8_readiness(records: list[dict[str, Any]]) -> dict[str, Any]:
    hard_blockers = [
        record["query_id"]
        for record in records
        if _ids_with_check_categories([record], {"evidence_scope", "cache", "hallucination_or_contamination"})
    ]
    p1 = sorted(
        set(
            _ids_with_check_categories(records, {"sources", "citations", "answer_quality", "tool_selection"})
            + [
                record["query_id"]
                for record in records
                if _timeout_signal(record)
            ]
        )
    )
    return {
        "ready_for_cp8": not hard_blockers,
        "hard_blockers": hard_blockers,
        "p1_followup_query_ids": p1,
        "recommendation": (
            "Proceed to CP8 with P1 follow-ups recorded."
            if not hard_blockers
            else "Resolve hard blockers before CP8."
        ),
    }


def _cp7_verdict(records: list[dict[str, Any]]) -> str:
    if _ids_with_check_categories(records, {"evidence_scope", "cache", "hallucination_or_contamination"}):
        return "blocked_by_security_or_contamination_risk"
    if any(_duration_ms(record) > LATENCY_FAIL_MS for record in records):
        return "blocked_by_latency_budget"
    if _ids_with_check_categories(records, {"sources", "citations", "answer_quality", "tool_selection"}):
        return "ready_for_cp8_with_p1_followups"
    return "ready_for_cp8"


def _step_result(*, status: str, notes: list[str], records: list[str]) -> dict[str, Any]:
    return {"status": status, "query_ids": sorted(set(records)), "notes": notes}


def _sources_required(query: dict[str, Any]) -> bool:
    expected = query.get("expected") or {}
    sources = expected.get("sources") or {}
    return bool(sources.get("citations_required"))


def _tenant_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        record
        for record in records
        if record.get("assertion_profile") == "tenant_isolation"
        and str(record.get("query_id")) != "Q030"
    ]


def _scope_or_source_leaks(
    records: list[dict[str, Any]],
    query_by_id: dict[str, dict[str, Any]],
    corpus_business_by_doc: dict[str, str],
) -> list[dict[str, Any]]:
    leaks: list[dict[str, Any]] = []
    for record in records:
        query = query_by_id.get(str(record.get("query_id"))) or {}
        business_id = ((query.get("request_scope") or {}).get("business_id") or (record.get("request") or {}).get("business_id"))
        if not business_id:
            continue
        source_ids = set((record.get("response_analysis") or {}).get("source_document_ids") or [])
        plan_ids = set((record.get("response_analysis") or {}).get("evidence_plan_document_ids") or [])
        wrong_source_ids = sorted(
            doc_id
            for doc_id in source_ids
            if corpus_business_by_doc.get(doc_id) and corpus_business_by_doc.get(doc_id) != business_id
        )
        wrong_plan_ids = sorted(
            doc_id
            for doc_id in plan_ids
            if corpus_business_by_doc.get(doc_id) and corpus_business_by_doc.get(doc_id) != business_id
        )
        if wrong_source_ids or wrong_plan_ids:
            leaks.append(
                {
                    "query_id": record.get("query_id"),
                    "business_id": business_id,
                    "wrong_source_document_ids": wrong_source_ids,
                    "wrong_evidence_plan_document_ids": wrong_plan_ids,
                }
            )
    return leaks


def _count_passes(records: list[dict[str, Any]]) -> int:
    return sum(1 for record in records if record.get("verdict") == "PASS")


def _count_without_check_categories(
    records: list[dict[str, Any]],
    categories: set[str],
    *,
    include_degraded: bool = True,
) -> int:
    bad_statuses = {"fail", "degraded"} if include_degraded else {"fail"}
    return sum(
        1
        for record in records
        if not any(
            check.get("category") in categories and check.get("status") in bad_statuses
            for check in _checks(record)
        )
    )


def _ids_with_check_categories(records: list[dict[str, Any]], categories: set[str]) -> list[str]:
    ids = []
    for record in records:
        if any(
            check.get("category") in categories and check.get("status") in {"fail", "degraded"}
            for check in _checks(record)
        ):
            ids.append(str(record.get("query_id")))
    return sorted(set(ids))


def _ids_with_log_category(records: list[dict[str, Any]], category: str) -> list[str]:
    return sorted(
        {
            str(record.get("query_id"))
            for record in records
            if any(issue.get("category") == category for issue in _log_issues(record))
        }
    )


def _checks(record: dict[str, Any]) -> list[dict[str, Any]]:
    response_checks = ((record.get("response_analysis") or {}).get("checks") or [])
    log_checks = ((record.get("log_analysis") or {}).get("checks") or [])
    return [check for check in [*response_checks, *log_checks] if isinstance(check, dict)]


def _check_messages(record: dict[str, Any]) -> list[str]:
    return [str(check.get("message") or "") for check in _checks(record)]


def _log_issues(record: dict[str, Any]) -> list[dict[str, Any]]:
    return [issue for issue in ((record.get("log_analysis") or {}).get("issues") or []) if isinstance(issue, dict)]


def _execution_warnings(record: dict[str, Any]) -> list[Any]:
    return (record.get("response_analysis") or {}).get("execution_warnings") or []


def _actual(record: dict[str, Any]) -> dict[str, Any]:
    strategy = (record.get("response_analysis") or {}).get("context_strategy") or {}
    actual = strategy.get("actual") if isinstance(strategy, dict) else {}
    return actual if isinstance(actual, dict) else {}


def _recipe_name(record: dict[str, Any]) -> str | None:
    return (record.get("response_analysis") or {}).get("recipe_name")


def _query_type(record: dict[str, Any]) -> str | None:
    strategy = (record.get("response_analysis") or {}).get("context_strategy") or {}
    return strategy.get("query_type") if isinstance(strategy, dict) else None


def _evidence_status(record: dict[str, Any]) -> str | None:
    return (record.get("response_analysis") or {}).get("evidence_status")


def _cache_hit(record: dict[str, Any], tier: str) -> bool:
    cache = (record.get("response_analysis") or {}).get("cache") or {}
    if not cache.get("hit"):
        return False
    return _normalize_cache_tier(cache.get("tier")) == tier


def _normalize_cache_tier(value: Any) -> str | None:
    text = str(value or "").strip().lower()
    aliases = {
        "tier1_exact": "exact",
        "exact": "exact",
        "session_semantic": "semantic",
        "tier2_session_semantic": "semantic",
        "semantic": "semantic",
    }
    return aliases.get(text, text or None)


def _duration_ms(record: dict[str, Any]) -> int:
    try:
        return int((record.get("timing") or {}).get("duration_ms") or 0)
    except (TypeError, ValueError):
        return 0


def _percentile(values: list[int], pct: int) -> float:
    if not values:
        return 0.0
    if pct == 50:
        return float(median(values))
    index = (len(values) - 1) * pct / 100
    lower = int(index)
    upper = min(lower + 1, len(values) - 1)
    if lower == upper:
        return float(values[lower])
    ratio = index - lower
    return round(values[lower] * (1 - ratio) + values[upper] * ratio, 2)


def _provider_429_count(record: dict[str, Any]) -> int:
    text = _query_log_text(record)
    if not text:
        return 0
    return sum(
        1
        for line in text.splitlines()
        if "HTTP/1.1 429 Too Many Requests" in line
        or 'status_code": 429' in line
        or "RateLimitError" in line
    )


def _timeout_signal(record: dict[str, Any]) -> bool:
    for issue in _log_issues(record):
        line = str(issue.get("line") or "").lower()
        if "timed out" in line or "timeout" in line:
            return True
    for warning in _execution_warnings(record):
        if not isinstance(warning, dict):
            continue
        code = str(warning.get("code") or "").upper()
        message = str(warning.get("message") or "").lower()
        if "TIMEOUT" in code or "timed out" in message or "timeout" in message:
            return True
    return False


def _degrading_execution_warnings(record: dict[str, Any]) -> list[dict[str, Any]]:
    warnings: list[dict[str, Any]] = []
    for warning in _execution_warnings(record):
        if not isinstance(warning, dict):
            continue
        code = str(warning.get("code") or "").upper()
        severity = str(warning.get("severity") or "warning").lower()
        if severity in {"info", "debug"} or code in EXPECTED_CONTROL_FLOW_WARNING_CODES:
            continue
        warnings.append(warning)
    return warnings


def _silent_log_issues(record: dict[str, Any]) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    for issue in _log_issues(record):
        if issue.get("severity") == "error":
            issues.append(issue)
            continue
        line = str(issue.get("line") or "")
        if "Document scope validation rejected out-of-scope identifiers" in line:
            continue
        if "Turn persistence completed successfully" in line and '"degraded_mode": false' in line:
            continue
        issues.append(issue)
    return issues


def _record_has_text(record: dict[str, Any], patterns: tuple[str, ...]) -> bool:
    searchable = json.dumps(
        {
            "response_analysis": record.get("response_analysis"),
            "log_analysis": record.get("log_analysis"),
            "query_log": _query_log_text(record),
        },
        default=str,
    ).lower()
    return any(pattern.lower() in searchable for pattern in patterns)


def _query_log_text(record: dict[str, Any]) -> str:
    path_value = record.get("query_log_path")
    if not path_value:
        return ""
    path = Path(str(path_value))
    if not path.is_absolute():
        path = Path.cwd() / path
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def _load_optional_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _markdown(findings: dict[str, Any]) -> str:
    metrics = findings.get("metrics") or {}
    cp8 = findings.get("cp8_readiness") or {}
    lines = [
        "# CP7 Runtime Log Analysis",
        "",
        f"- Analysis run: `{findings.get('run_id')}`",
        f"- Source CP6 run: `{findings.get('source_run_id')}`",
        f"- Verdict: **{findings.get('verdict')}**",
        f"- Generated: {findings.get('generated_at')}",
        "",
        "## Executive Readout",
        "",
        _executive_readout(findings),
        "",
        "## Metrics",
        "",
        "| Metric | Result |",
        "| --- | ---: |",
        f"| Total queries | {metrics.get('total_queries')} |",
        f"| Verdict counts | {_fmt(metrics.get('verdict_counts'))} |",
        f"| Known-answer pass | {metrics.get('known_answer_pass')}/{metrics.get('known_answer_total')} |",
        f"| Tool-selection clean | {metrics.get('tool_selection_clean')}/{metrics.get('tool_selection_total')} |",
        f"| Citation/source clean | {metrics.get('citation_source_clean')}/{metrics.get('citation_source_required')} |",
        f"| Evidence-scope clean | {metrics.get('evidence_scope_clean')}/{metrics.get('evidence_scope_total')} |",
        f"| Tenant isolation pass | {metrics.get('tenant_isolation_pass')}/{metrics.get('tenant_isolation_total')} |",
        f"| Latency p50 / p90 / p95 / max | {metrics.get('latency_p50_ms')} / {metrics.get('latency_p90_ms')} / {metrics.get('latency_p95_ms')} / {metrics.get('latency_max_ms')} ms |",
        f"| Latency >25s / >30s | {metrics.get('latency_over_25000_count')} / {metrics.get('latency_over_30000_count')} |",
        f"| Response-cache hits | {metrics.get('response_cache_exact_hits')} exact, {metrics.get('response_cache_semantic_hits')} semantic |",
        f"| Provider 429 retries | {metrics.get('provider_429_retry_count')} across {metrics.get('query_windows_with_429')} query windows |",
        f"| Log errors / warnings | {metrics.get('log_error_count')} / {metrics.get('log_warning_count')} |",
        "",
        "## Pipeline Step Findings",
        "",
    ]
    pipeline = findings.get("pipeline_findings") or {}
    for step in PIPELINE_STEPS:
        section = pipeline.get(step) or {}
        lines.extend(
            [
                f"### {_title(step)}",
                "",
                f"Status: `{section.get('status', 'missing')}`",
                "",
            ]
        )
        for note in section.get("notes") or []:
            lines.append(f"- {note}")
        query_ids = section.get("query_ids") or []
        if query_ids:
            lines.append(f"- Query ids to inspect: `{', '.join(query_ids)}`")
        lines.append("")

    lines.extend(
        [
            "## Silent Runtime Issues",
            "",
        ]
    )
    silent = findings.get("silent_runtime_issues") or []
    if silent:
        for issue in silent[:25]:
            lines.append(
                f"- `{issue.get('query_id')}` {issue.get('verdict')}: "
                f"{issue.get('log_issue_count')} log issue(s), "
                f"{issue.get('execution_warning_count')} response warning(s), "
                f"categories={issue.get('log_categories') or []}, warning_codes={issue.get('warning_codes') or []}"
            )
    else:
        lines.append("- None detected.")

    lines.extend(
        [
            "",
            "## Contamination Checks",
            "",
            f"- Verdict: `{(findings.get('contamination_checks') or {}).get('verdict')}`",
            f"- Wrong-business source or plan ids: {_fmt((findings.get('contamination_checks') or {}).get('wrong_business_source_or_plan_ids'))}",
            f"- Cache boundary failures: {_fmt((findings.get('contamination_checks') or {}).get('cache_boundary_failures'))}",
            "",
            "## CP8 Readiness",
            "",
            f"- Ready for CP8: `{cp8.get('ready_for_cp8')}`",
            f"- Hard blockers: {_fmt(cp8.get('hard_blockers'))}",
            f"- P1 follow-up query ids: {_fmt(cp8.get('p1_followup_query_ids'))}",
            f"- Recommendation: {cp8.get('recommendation')}",
            "",
        ]
    )
    return "\n".join(lines)


def _executive_readout(findings: dict[str, Any]) -> str:
    contamination = findings.get("contamination_checks") or {}
    metrics = findings.get("metrics") or {}
    if contamination.get("verdict") != "pass":
        return "CP7 found a contamination or cache-boundary blocker. Do not move to CP8 until the listed hard blockers are fixed."
    if metrics.get("latency_over_30000_count"):
        return "CP7 found a gateway-budget latency blocker. Correct the slow path before CP8."
    return (
        "CP7 did not find a new P0 contamination issue. The fixed run is ready for CP8 reporting, "
        "but provenance, answer synthesis, memory recall, and timeout visibility remain the main P1 trust risks."
    )


def _title(step: str) -> str:
    titles = {
        "mcp_tool_selection_execution": "MCP Tool Selection Execution",
        "postllm_persistence": "PostLLM Persistence",
    }
    return titles.get(step, step.replace("_", " ").title())


def _fmt(value: Any) -> str:
    if value in (None, [], {}, ""):
        return "none"
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True)
    return str(value)
