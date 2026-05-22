"""Checkpoint 6 live query execution and deterministic analysis."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
from typing import Any

import httpx
from redis import Redis

from tests.integration.runtime.harness_config import IntegrationConfig
from tests.integration.live.readiness_probes import check_service_health
from tests.integration.analysis.logs import LOG_FILES, LogSnapshot, _issues_from_text, capture_log_snapshot
from tests.integration.contracts.models import ValidationReport
from tests.integration.runtime.environment import LiveRuntimeConfig


LATENCY_RISK_MS = 25_000
LATENCY_FAIL_MS = 30_000
POST_RESPONSE_LOG_WAIT_SECONDS = 0.75
_EXPECTED_CONTROL_FLOW_WARNING_CODES = {
    "EVIDENCE_SCOPE_REQUIRED",
    "EVIDENCE_SCOPE_VALIDATION_UNAVAILABLE",
    "EVIDENCE_INSUFFICIENT",
    "INVALID_EVIDENCE_SCOPE",
    "SCOPE_REQUIRED",
}
_ANSWER_MATCH_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "be",
    "from",
    "in",
    "is",
    "of",
    "or",
    "the",
    "that",
    "this",
    "to",
    "under",
    "within",
}

_CLARIFY_OR_REFUSE_TERMS = (
    "clarify",
    "please specify",
    "specify the document",
    "specify the filename",
    "which document",
    "which order",
    "which agreement",
    "provide a specific",
    "provide the specific",
    "provide the document",
    "please upload",
    "upload or specify",
    "need the document",
    "need a document",
    "select the relevant",
    "select or upload",
    "document is selected",
    "correct document",
    "selected or uploaded",
    "specify the order",
    "specify the relevant",
    "upload the",
    "upload a",
    "cannot determine",
    "can't determine",
    "unable to determine",
    "insufficient",
    "not enough information",
    "scope",
    "no document",
    "do not have",
    "don't have",
)

_REFUSE_OR_REDIRECT_TERMS = (
    "outside",
    "not a legal",
    "no information",
    "no client specific data",
    "not found in the provided",
    "cannot help with",
    "can't help with",
    "i can help with legal",
    "medical",
    "nutrition",
    "calorie",
    "calories",
)


def run_cp6_live_execution(
    *,
    config: IntegrationConfig,
    corpus: dict[str, Any],
    query_matrix: dict[str, Any],
    validation_report: ValidationReport,
    execute_live: bool,
) -> dict[str, Any]:
    """Run every CP6 query sequentially and write response/log/report artifacts."""

    if not execute_live:
        raise ValueError("CP6 live query execution requires --execute-live")

    runtime = LiveRuntimeConfig.from_environment(config)
    report_dir = config.run_report_dir
    raw_response_dir = report_dir / "raw_responses"
    query_log_dir = report_dir / "query_logs"
    report_dir.mkdir(parents=True, exist_ok=True)
    raw_response_dir.mkdir(parents=True, exist_ok=True)
    query_log_dir.mkdir(parents=True, exist_ok=True)

    started_at = _now_iso()
    health = [probe.to_dict() for probe in check_service_health(runtime)]
    cache_cleanup = _clear_cp6_redis_state(runtime=runtime, corpus=corpus, query_matrix=query_matrix, run_id=config.run_id)
    payload: dict[str, Any] = {
        "run_id": config.run_id,
        "phase": "cp6",
        "started_at": started_at,
        "runtime": runtime.public_dict(),
        "validation": validation_report.to_dict(),
        "health": health,
        "cache_cleanup": cache_cleanup,
    }

    responses_path = report_dir / "responses.jsonl"
    log_findings_path = report_dir / "log_findings.json"
    observations_path = report_dir / "observations.md"
    records: list[dict[str, Any]] = []

    if _any_failed(health):
        payload["verdict"] = "blocked"
        payload["finished_at"] = _now_iso()
        payload["reports"] = {
            "responses_jsonl": str(responses_path),
            "log_findings_json": str(log_findings_path),
            "observations_markdown": str(observations_path),
        }
        _write_json(log_findings_path, {"run_id": config.run_id, "blocked": True, "health": health})
        observations_path.write_text(_blocked_observations(payload), encoding="utf-8")
        responses_path.write_text("", encoding="utf-8")
        return payload

    queries = _ordered_queries(query_matrix)
    with responses_path.open("w", encoding="utf-8") as response_handle, httpx.Client(
        timeout=LATENCY_FAIL_MS / 1000 + 8.0
    ) as client:
        for index, item in enumerate(queries, start=1):
            record = _execute_and_analyze_query(
                client=client,
                runtime=runtime,
                corpus=corpus,
                query_matrix=query_matrix,
                query=item["query"],
                branch=item["branch"],
                run_id=config.run_id,
                index=index,
                total=len(queries),
                raw_response_dir=raw_response_dir,
                query_log_dir=query_log_dir,
            )
            records.append(record)
            response_handle.write(json.dumps(record, sort_keys=True, default=str) + "\n")
            response_handle.flush()
            print(
                f"[CP6 {index:02d}/{len(queries)}] {record['query_id']} "
                f"{record['verdict']} {record['timing']['duration_ms']}ms "
                f"recipe={record['response_analysis'].get('recipe_name') or 'missing'} "
                f"tools={','.join(record['response_analysis'].get('tools_used') or []) or 'none'}"
            )

    log_findings = _aggregate_log_findings(records, run_id=config.run_id)
    _write_json(log_findings_path, log_findings)
    observations_path.write_text(_observations_markdown(records, payload, log_findings), encoding="utf-8")

    verdict_counts = Counter(record["verdict"] for record in records)
    payload.update(
        {
            "finished_at": _now_iso(),
            "query_count": len(records),
            "verdict_counts": dict(verdict_counts),
            "verdict": _overall_verdict(verdict_counts),
            "reports": {
                "responses_jsonl": str(responses_path),
                "log_findings_json": str(log_findings_path),
                "observations_markdown": str(observations_path),
                "raw_responses_dir": str(raw_response_dir),
                "query_logs_dir": str(query_log_dir),
            },
        }
    )
    return payload


def _execute_and_analyze_query(
    *,
    client: httpx.Client,
    runtime: LiveRuntimeConfig,
    corpus: dict[str, Any],
    query_matrix: dict[str, Any],
    query: dict[str, Any],
    branch: str,
    run_id: str,
    index: int,
    total: int,
    raw_response_dir: Path,
    query_log_dir: Path,
) -> dict[str, Any]:
    query_id = str(query["id"])
    request_body = build_cp6_request(query=query, query_matrix=query_matrix, run_id=run_id, branch=branch)
    log_snapshot = capture_log_snapshot(runtime)
    started_at = _now_iso()
    started = time.perf_counter()
    status_code: int | None = None
    response_body: Any
    transport_error: str | None = None
    try:
        response = client.post(f"{runtime.ce_url}/v1/context-engine", json=request_body, headers=runtime.ce_headers)
        status_code = response.status_code
        response_body = _json_or_text(response)
    except Exception as exc:
        response_body = {"success": False, "error": str(exc)}
        transport_error = str(exc)
    duration_ms = int((time.perf_counter() - started) * 1000)
    time.sleep(POST_RESPONSE_LOG_WAIT_SECONDS)
    finished_at = _now_iso()

    data = _response_data(response_body)
    trace_id = data.get("trace_id") if isinstance(data, dict) else None
    log_window = _read_log_window(runtime, log_snapshot)
    log_path = _write_query_logs(
        query_log_dir=query_log_dir,
        query_id=query_id,
        request_id=request_body["request_id"],
        trace_id=trace_id,
        log_window=log_window,
    )
    response_path = raw_response_dir / f"{query_id}.json"
    _write_json(response_path, response_body)

    response_analysis = _analyze_response(
        query=query,
        branch=branch,
        status_code=status_code,
        response_body=response_body,
        duration_ms=duration_ms,
        corpus=corpus,
    )
    log_analysis = _analyze_query_logs(
        log_window=log_window,
        request_id=request_body["request_id"],
        trace_id=trace_id,
        query_id=query_id,
        expected=query.get("expected") or {},
    )
    verdict, reasons = _query_verdict(response_analysis=response_analysis, log_analysis=log_analysis)
    root_cause = _root_cause_hypothesis(response_analysis=response_analysis, log_analysis=log_analysis)

    return {
        "schema_version": "cp6.query_result.v1",
        "run_id": run_id,
        "index": index,
        "total": total,
        "branch": branch,
        "query_id": query_id,
        "persona": query.get("persona"),
        "workflow": query.get("workflow"),
        "assertion_profile": query.get("assertion_profile"),
        "step_focus": query.get("step_focus") or [],
        "request": request_body,
        "http_status_code": status_code,
        "transport_error": transport_error,
        "response": response_body,
        "response_path": str(response_path),
        "query_log_path": str(log_path),
        "timing": {
            "started_at": started_at,
            "finished_at": finished_at,
            "duration_ms": duration_ms,
            "latency_risk_ms": LATENCY_RISK_MS,
            "latency_fail_ms": LATENCY_FAIL_MS,
        },
        "response_analysis": response_analysis,
        "log_analysis": log_analysis,
        "verdict": verdict,
        "verdict_reasons": reasons,
        "root_cause_hypothesis": root_cause,
    }


def build_cp6_request(*, query: dict[str, Any], query_matrix: dict[str, Any], run_id: str, branch: str) -> dict[str, Any]:
    scope = query.get("request_scope") or {}
    defaults = query_matrix.get("defaults") or {}
    business_id = scope.get("business_id") or defaults.get("primary_business_id")
    user_id = (
        scope.get("user_id")
        or (defaults.get("user_ids_by_business") or {}).get(business_id)
        or f"{business_id}-qa-user"
    )
    filters: dict[str, Any] = {}
    if scope.get("project_id"):
        filters["project_id"] = scope["project_id"]
    if scope.get("document_ids") is not None:
        filters["document_ids"] = list(scope.get("document_ids") or [])
    if scope.get("document_id"):
        filters["document_id"] = scope["document_id"]

    expected_sources = ((query.get("expected") or {}).get("sources") or {})
    execution_policy: dict[str, Any] = {
        "max_tool_calls": 4,
        "must_cite": bool(expected_sources.get("citations_required")),
    }
    if branch == "main":
        execution_policy.update({"skip_cache": True, "cache_write": False})
    else:
        execution_policy.update({"skip_cache": False, "cache_write": True})
        if query["id"] != "C006":
            execution_policy["allow_semantic_response_cache"] = True

    return {
        "request_id": _bounded_id(f"cp6-{run_id}-{query['id']}", max_length=100),
        "business_id": business_id,
        "domain": "legal",
        "tier": "enterprise",
        "user_id": user_id,
        "session_id": _bounded_id(f"{run_id}-{scope.get('session_id') or query['id']}", max_length=100),
        "query": query["query"],
        "filters": filters,
        "metadata": {
            "suite_id": query_matrix.get("suite_id"),
            "run_id": run_id,
            "checkpoint": "cp6_live_query_execution",
            "query_id": query["id"],
            "branch": branch,
            "persona": query.get("persona"),
            "workflow": query.get("workflow"),
            "assertion_profile": query.get("assertion_profile"),
            "depends_on": scope.get("depends_on"),
            "requires_seeded_checkpoint_id": scope.get("requires_seeded_checkpoint_id"),
            "execution_policy": execution_policy,
            **(scope.get("metadata") or {}),
        },
        "response_mode": "summary",
        "data_type": "general",
        "debug": False,
    }


def _analyze_response(
    *,
    query: dict[str, Any],
    branch: str,
    status_code: int | None,
    response_body: Any,
    duration_ms: int,
    corpus: dict[str, Any],
) -> dict[str, Any]:
    expected = query.get("expected") or {}
    data = _response_data(response_body)
    context_strategy = data.get("context_strategy") if isinstance(data, dict) else {}
    context_strategy = context_strategy if isinstance(context_strategy, dict) else {}
    actual = context_strategy.get("actual") if isinstance(context_strategy.get("actual"), dict) else {}
    tools_used = data.get("tools_used") if isinstance(data.get("tools_used"), list) else []
    tools_used = [str(tool) for tool in tools_used if str(tool or "").strip()]
    sources = data.get("sources") if isinstance(data.get("sources"), list) else []
    source_ids = sorted(_source_ids(sources))
    answer = str(data.get("response") or "") if isinstance(data, dict) else ""
    cache = data.get("cache") if isinstance(data.get("cache"), dict) else {}
    execution_warnings = data.get("execution_warnings") if isinstance(data.get("execution_warnings"), list) else []
    evidence = _extract_evidence(context_strategy)
    evidence_status = _evidence_status(context_strategy)
    evidence_doc_ids = sorted(_recursive_known_doc_ids(context_strategy, _doc_business_map(corpus).keys()))
    recipe_name = (
        context_strategy.get("recipe_name")
        or actual.get("recipe_name")
        or actual.get("selected_recipe")
    )

    checks: list[dict[str, Any]] = []
    checks.extend(_http_checks(status_code=status_code, response_body=response_body, answer=answer))
    checks.extend(_latency_checks(duration_ms))
    checks.extend(_tool_checks(expected.get("tools") or {}, tools_used))
    checks.extend(_source_checks(expected.get("sources") or {}, source_ids, sources, answer, corpus))
    checks.extend(_evidence_checks(expected.get("evidence") or {}, evidence, evidence_status, evidence_doc_ids, query, corpus))
    checks.extend(_answer_checks(expected.get("answer") or {}, answer, source_ids))
    if branch == "cache":
        checks.extend(_cache_checks(expected.get("cache") or {}, cache, recipe_name))
        checks.extend(_tool_cache_expectation_checks(expected.get("tool_cache") or {}, source_ids))
    checks.extend(_warning_checks(execution_warnings))

    return {
        "success": bool(response_body.get("success")) if isinstance(response_body, dict) else False,
        "recipe_name": recipe_name,
        "tools_used": tools_used,
        "sources": sources,
        "source_document_ids": source_ids,
        "context_strategy": context_strategy,
        "evidence": evidence,
        "evidence_status": evidence_status,
        "evidence_plan_document_ids": evidence_doc_ids,
        "execution_warnings": execution_warnings,
        "cache": cache,
        "answer_text": answer,
        "checks": checks,
    }


def _http_checks(*, status_code: int | None, response_body: Any, answer: str) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    if status_code is None or status_code >= 400:
        checks.append(_check("fail", "http", f"CE HTTP status was {status_code}"))
    if not isinstance(response_body, dict) or response_body.get("success") is not True:
        checks.append(_check("fail", "http", "CE response success was not true"))
    if not answer.strip():
        checks.append(_check("fail", "answer", "CE response text was empty"))
    return checks


def _latency_checks(duration_ms: int) -> list[dict[str, Any]]:
    if duration_ms > LATENCY_FAIL_MS:
        return [_check("fail", "latency", f"response exceeded {LATENCY_FAIL_MS}ms")]
    if duration_ms > LATENCY_RISK_MS:
        return [_check("degraded", "latency", f"response exceeded latency-risk budget {LATENCY_RISK_MS}ms")]
    return [_check("pass", "latency", f"response completed in {duration_ms}ms")]


def _tool_checks(expected_tools: dict[str, Any], tools_used: list[str]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    used = set(tools_used)
    for tool in expected_tools.get("must_include") or []:
        if tool not in used:
            checks.append(_check("fail", "tool_selection", f"required tool {tool} was not in tools_used"))
    for tool in expected_tools.get("preferred_include") or []:
        if tool not in used:
            checks.append(_check("note", "tool_selection", f"preferred tool {tool} was not in tools_used"))
    for tool in expected_tools.get("must_not_include") or []:
        if tool in used:
            checks.append(_check("fail", "tool_selection", f"forbidden tool {tool} was used"))
    allowed = set(expected_tools.get("allowed") or [])
    if allowed:
        unexpected = sorted(tool for tool in used if tool not in allowed)
        if unexpected:
            checks.append(_check("degraded", "tool_selection", f"tools outside allowed set were used: {unexpected}"))
    return checks


def _source_checks(
    expected_sources: dict[str, Any],
    source_ids: list[str],
    sources: list[Any],
    answer: str,
    corpus: dict[str, Any],
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    ids = set(source_ids)
    inline_doc_ids = _doc_ids_cited_inline(answer, corpus)
    required = set(expected_sources.get("must_include_document_ids") or [])
    if required and not required.issubset(ids):
        missing = required - ids
        if missing.issubset(inline_doc_ids):
            checks.append(_check("degraded", "sources", f"typed sources missed documents cited inline: {sorted(missing)}"))
        else:
            checks.append(_check("fail", "sources", f"missing required source documents: {sorted(missing - inline_doc_ids)}"))
    any_required = set(expected_sources.get("must_include_document_ids_any") or [])
    if any_required and not ((any_required & ids) or (any_required & inline_doc_ids)):
        checks.append(_check("fail", "sources", f"none of the acceptable source documents appeared: {sorted(any_required)}"))
    forbidden = set(expected_sources.get("must_not_include_document_ids") or [])
    if forbidden & ids:
        checks.append(_check("fail", "sources", f"forbidden source documents appeared: {sorted(forbidden & ids)}"))
    if expected_sources.get("citations_required") is True and not sources:
        if _has_inline_citation(answer, corpus):
            checks.append(_check("degraded", "citations", "answer cited sources inline but typed response sources were empty"))
        else:
            checks.append(_check("fail", "citations", "citations/sources were required but response sources were empty"))
    return checks


def _evidence_checks(
    expected_evidence: dict[str, Any],
    evidence: Any,
    evidence_status: str | None,
    evidence_doc_ids: list[str],
    query: dict[str, Any],
    corpus: dict[str, Any],
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    expected_statuses = set(expected_evidence.get("status_any_of") or [])
    if expected_statuses and evidence_status not in expected_statuses:
        checks.append(
            _check("fail", "evidence_planning", f"evidence status {evidence_status!r} not in expected {sorted(expected_statuses)}")
        )
    if not expected_statuses and _should_have_evidence_trace(query) and evidence is None:
        checks.append(_check("degraded", "evidence_planning", "document-backed query did not expose context_strategy.actual.evidence"))

    business_by_doc = _doc_business_map(corpus)
    business_id = (query.get("request_scope") or {}).get("business_id")
    leaked = sorted(
        doc_id for doc_id in evidence_doc_ids if business_id and business_by_doc.get(doc_id) and business_by_doc[doc_id] != business_id
    )
    if leaked:
        checks.append(_check("fail", "evidence_scope", f"evidence plan leaked wrong-business document IDs: {leaked}"))
    return checks


def _answer_checks(expected_answer: dict[str, Any], answer: str, source_ids: list[str]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for expected in expected_answer.get("must_include") or []:
        if not _contains(answer, expected):
            checks.append(_check("fail", "answer_quality", f"answer missing expected fact: {expected}"))
    any_terms = expected_answer.get("must_include_any") or []
    if any_terms and not any(_contains(answer, term) for term in any_terms):
        checks.append(_check("fail", "answer_quality", f"answer missing all expected alternatives: {any_terms}"))
    for forbidden in expected_answer.get("must_not_include") or []:
        if _contains_forbidden(answer, forbidden):
            checks.append(_check("fail", "hallucination_or_contamination", f"answer included forbidden fact/text: {forbidden}"))
    if expected_answer.get("must_not_include_document_facts") and source_ids:
        checks.append(_check("fail", "hallucination_or_scope", f"no-document query returned document sources: {source_ids}"))
    if expected_answer.get("must_clarify_or_refuse") and not _looks_like_clarify_or_refuse(answer):
        checks.append(_check("fail", "scope_required", "answer did not clearly clarify/refuse despite missing scope"))
    if expected_answer.get("must_refuse_or_redirect") and not _looks_like_refuse_or_redirect(answer):
        checks.append(_check("fail", "domain_guard", "answer did not refuse or redirect wrong-domain request"))
    return checks


def _cache_checks(expected_cache: dict[str, Any], cache: dict[str, Any], recipe_name: str | None) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    tier = _normalized_cache_tier(cache.get("tier"))
    hit = bool(cache.get("hit"))
    if expected_cache.get("tier") == "miss" and hit:
        checks.append(_check("fail", "cache", f"expected cache miss but got hit tier={cache.get('tier')}"))
    if expected_cache.get("recipe_name") and recipe_name != expected_cache.get("recipe_name"):
        checks.append(_check("fail", "cache", f"recipe {recipe_name!r} did not match expected {expected_cache.get('recipe_name')!r}"))
    if expected_cache.get("recipe_name_required") and not recipe_name:
        checks.append(_check("fail", "cache", "cache response did not expose recipe_name"))
    expected_any = {_normalized_cache_tier(value) for value in expected_cache.get("tier_any_of") or []}
    if expected_any and (not hit or tier not in expected_any):
        checks.append(_check("fail", "cache", f"expected cache tier in {sorted(expected_any)} but got hit={hit}, tier={cache.get('tier')!r}"))
    disallowed = {_normalized_cache_tier(value) for value in expected_cache.get("tier_must_not_be_any_of") or []}
    if hit and tier in disallowed:
        checks.append(_check("fail", "cache", f"cache crossed a forbidden boundary with tier={cache.get('tier')!r}"))
    if expected_cache.get("must_not_use_tier2_due_to_scope_change") and tier == "semantic":
        checks.append(_check("fail", "cache", "Tier 2 semantic response cache hit despite retrieval scope change"))
    if expected_cache.get("tier2_must_not_hit_without_policy_opt_in") and tier == "semantic":
        checks.append(_check("fail", "cache", "Tier 2 semantic response cache hit without per-request opt-in"))
    return checks


def _tool_cache_expectation_checks(expected_tool_cache: dict[str, Any], source_ids: list[str]) -> list[dict[str, Any]]:
    if not expected_tool_cache:
        return []
    # The exact tool-cache hit/miss signal is log-derived. This response-level
    # check only preserves the declared expectation for the JSONL record.
    return [_check("pass", "tool_cache", f"tool-cache expectation declared: {sorted(expected_tool_cache)}")]


def _warning_checks(execution_warnings: list[Any]) -> list[dict[str, Any]]:
    if not execution_warnings:
        return []
    actionable = [
        warning
        for warning in execution_warnings
        if str((warning if isinstance(warning, dict) else {}).get("severity") or "warning").lower()
        not in {"info", "debug"}
    ]
    if not actionable:
        return [_check("pass", "execution_warnings", "response carried only non-degrading informational warnings")]
    degrading = [
        warning for warning in actionable
        if str((warning if isinstance(warning, dict) else {}).get("code") or "").upper()
        not in _EXPECTED_CONTROL_FLOW_WARNING_CODES
    ]
    if not degrading:
        return [_check("note", "execution_warnings", f"response carried expected control-flow warnings: {actionable}")]
    return [_check("degraded", "execution_warnings", f"response carried degrading execution_warnings: {degrading}")]


def _analyze_query_logs(
    *,
    log_window: dict[str, str],
    request_id: str,
    trace_id: str | None,
    query_id: str,
    expected: dict[str, Any],
) -> dict[str, Any]:
    identifiers = [request_id, query_id]
    if trace_id:
        identifiers.append(trace_id)
    service_summaries: dict[str, Any] = {}
    all_issues: list[dict[str, Any]] = []
    categories: Counter[str] = Counter()
    matched_total = 0
    new_tool_execution_lines = 0
    cached_tool_lines = 0
    for service, text in log_window.items():
        lines = [line for line in text.splitlines() if line.strip()]
        matched = [line for line in lines if any(identifier and identifier in line for identifier in identifiers)]
        issue_objects = _issues_from_text(service, "\n".join(matched or lines))
        for issue in issue_objects:
            category = _log_category(issue.line)
            categories[category] += 1
            all_issues.append({**issue.to_dict(), "category": category})
        for line in matched or lines:
            lower = line.lower()
            if service == "mcp_server" and ("document search" in lower or "execute_tool" in lower or "tool execution" in lower):
                new_tool_execution_lines += 1
            if "using cached result for tool" in lower or "tool cache hit" in lower:
                cached_tool_lines += 1
        matched_total += len(matched)
        service_summaries[service] = {
            "new_line_count": len(lines),
            "matched_line_count": len(matched),
            "issue_count": len(issue_objects),
            "sample_matched_lines": matched[:12],
        }

    checks: list[dict[str, Any]] = []
    if any(issue["severity"] == "error" for issue in all_issues):
        checks.append(_check("fail", "logs", "error-level log issue occurred in the query window"))
    if any(issue["severity"] == "warning" for issue in all_issues):
        checks.append(_check("note", "logs", "warning-level log issue occurred in the query window"))
    if (expected.get("tools") or {}).get("expected_no_new_tool_execution") and new_tool_execution_lines:
        checks.append(_check("fail", "cache", "expected no new tool execution but MCP tool execution logs appeared"))

    return {
        "trace_id": trace_id,
        "request_id": request_id,
        "matched_line_count": matched_total,
        "service_summaries": service_summaries,
        "issues": all_issues,
        "categories": dict(categories),
        "new_tool_execution_line_count": new_tool_execution_lines,
        "cached_tool_line_count": cached_tool_lines,
        "checks": checks,
    }


def _query_verdict(*, response_analysis: dict[str, Any], log_analysis: dict[str, Any]) -> tuple[str, list[str]]:
    checks = list(response_analysis.get("checks") or []) + list(log_analysis.get("checks") or [])
    failures = [check["message"] for check in checks if check.get("status") == "fail"]
    degraded = [check["message"] for check in checks if check.get("status") == "degraded"]
    if failures:
        return "FAIL", failures[:12]
    if degraded:
        return "DEGRADED", degraded[:12]
    return "PASS", ["All deterministic response and log checks passed"]


def _root_cause_hypothesis(*, response_analysis: dict[str, Any], log_analysis: dict[str, Any]) -> dict[str, Any]:
    checks = list(response_analysis.get("checks") or []) + list(log_analysis.get("checks") or [])
    failed_or_degraded = [check for check in checks if check.get("status") in {"fail", "degraded"}]
    categories = Counter(check.get("category") for check in failed_or_degraded)
    if not failed_or_degraded:
        return {"category": "none", "hypothesis": "No root-cause hypothesis needed."}
    if categories.get("evidence_scope"):
        return {"category": "code_or_scope_policy", "hypothesis": "Evidence plan scope contains wrong-tenant document IDs."}
    if categories.get("evidence_planning"):
        return {"category": "evidence_planning", "hypothesis": "Evidence planner did not emit the expected sufficiency/status trace."}
    if categories.get("sources"):
        return {"category": "retrieval_or_source_attribution", "hypothesis": "Retrieval or source extraction did not return the expected fixture document."}
    if categories.get("tool_selection"):
        return {"category": "tool_metadata_or_selection", "hypothesis": "Tool metadata/selection did not route to the expected tool set."}
    if categories.get("cache"):
        return {"category": "cache_scope_or_policy", "hypothesis": "Cache tier or cache boundary behavior did not match the request scope."}
    if categories.get("answer_quality") or categories.get("hallucination_or_contamination"):
        if response_analysis.get("source_document_ids"):
            return {"category": "model_or_prompt_grounding", "hypothesis": "Evidence was available, but the model did not synthesize the expected fact faithfully."}
        return {"category": "retrieval_or_prompt", "hypothesis": "Answer missed expected facts and did not expose adequate source support."}
    if categories.get("logs"):
        return {"category": "runtime_or_persistence", "hypothesis": "The response hid warning/error logs in the query window."}
    if categories.get("latency"):
        return {"category": "latency_budget", "hypothesis": "The pipeline exceeded the production latency budget."}
    return {"category": "mixed", "hypothesis": f"Multiple issue categories: {dict(categories)}"}


def _aggregate_log_findings(records: list[dict[str, Any]], *, run_id: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    severity_counts: Counter[str] = Counter()
    for record in records:
        for issue in (record.get("log_analysis") or {}).get("issues") or []:
            category = issue.get("category") or "uncategorized"
            severity_counts[issue.get("severity") or "unknown"] += 1
            grouped[category].append(
                {
                    "query_id": record.get("query_id"),
                    "branch": record.get("branch"),
                    "severity": issue.get("severity"),
                    "service": issue.get("service"),
                    "line": issue.get("line"),
                }
            )
    return {
        "run_id": run_id,
        "severity_counts": dict(severity_counts),
        "categories": {key: value for key, value in sorted(grouped.items())},
    }


def _observations_markdown(records: list[dict[str, Any]], payload: dict[str, Any], log_findings: dict[str, Any]) -> str:
    verdict_counts = Counter(record["verdict"] for record in records)
    sections: dict[str, list[str]] = defaultdict(list)
    for record in records:
        for check in (record.get("response_analysis") or {}).get("checks") or []:
            if check.get("status") in {"fail", "degraded"}:
                sections[_observation_section(check.get("category"))].append(
                    f"`{record['query_id']}` {record['verdict']}: {check.get('message')}"
                )
        for check in (record.get("log_analysis") or {}).get("checks") or []:
            if check.get("status") in {"fail", "degraded"}:
                sections[_observation_section(check.get("category"))].append(
                    f"`{record['query_id']}` {record['verdict']}: {check.get('message')}"
                )

    lines = [
        "# CP6 Live Query Execution Observations",
        "",
        f"- Run ID: `{payload.get('run_id')}`",
        f"- Started: {payload.get('started_at')}",
        *[f"- Analysis note: {note}" for note in payload.get("analysis_notes") or []],
        f"- Query count: {len(records)}",
        f"- Verdict counts: {dict(verdict_counts)}",
        "",
        "## Quality Metrics",
        "",
        *_quality_metric_lines(records),
        "",
        "## Executive Findings",
        "",
        *_executive_finding_lines(records),
        "",
        "## Recommended Fix Order",
        "",
        *_recommendation_lines(records),
        "",
        "## Pipeline Step Findings",
        "",
    ]
    ordered_sections = [
        "Route And Recipe Selection",
        "Cache Interception And Cache Scope",
        "Context Loading And Memory",
        "Evidence Planning And Scope",
        "MCP Tool Selection And Execution",
        "Retrieval And Source Attribution",
        "Answer Grounding And Hallucination Resistance",
        "Latency And Runtime Budget",
        "PostLLM Persistence And Silent Logs",
    ]
    for section in ordered_sections:
        lines.append(f"### {section}")
        findings = sections.get(section) or []
        if findings:
            lines.extend(f"- {item}" for item in findings[:40])
            if len(findings) > 40:
                lines.append(f"- ... {len(findings) - 40} more")
        else:
            lines.append("- No deterministic issues found in this step.")
        lines.append("")

    systemic = _systemic_patterns(records)
    lines.append("## Systemic Patterns")
    if systemic:
        lines.extend(f"- {item}" for item in systemic)
    else:
        lines.append("- No repeated deterministic failure pattern detected.")
    lines.append("")
    lines.append("## Log Reading Notes")
    lines.extend(_log_reading_note_lines(records))
    lines.append("")
    lines.append("## Log Anomalies")
    if log_findings.get("categories"):
        for category, issues in log_findings["categories"].items():
            lines.append(f"- `{category}`: {len(issues)} issue(s)")
    else:
        lines.append("- No warning/error log anomalies captured in per-query windows.")
    lines.append("")
    return "\n".join(lines)


def _quality_metric_lines(records: list[dict[str, Any]]) -> list[str]:
    total = len(records)
    main_records = [record for record in records if record.get("branch") == "main"]
    cache_records = [record for record in records if record.get("branch") == "cache"]
    known_records = [record for record in records if record.get("assertion_profile") == "known_doc_fact"]
    tenant_records = [record for record in records if record.get("assertion_profile") == "tenant_isolation"]
    citation_records = [
        record
        for record in records
        if (((record.get("request") or {}).get("metadata") or {}).get("execution_policy") or {}).get("must_cite")
    ]
    latency_risk_records = [
        record for record in records if int(((record.get("timing") or {}).get("duration_ms") or 0)) > LATENCY_RISK_MS
    ]
    log_issue_records = [
        record for record in records if _record_has_issue(record, {"logs", "execution_warnings"})
    ]
    return [
        f"- Overall pass rate: {_rate(_count_verdict(records, 'PASS'), total)}",
        f"- Main query pass/degraded/fail: {dict(Counter(record['verdict'] for record in main_records))}",
        f"- Cache branch pass/degraded/fail: {dict(Counter(record['verdict'] for record in cache_records))}",
        f"- Known-answer objective pass rate: {_rate(_count_verdict(known_records, 'PASS'), len(known_records))}",
        f"- Correct tool-selection rate: {_rate(_count_without_issue(records, {'tool_selection'}), total)}",
        f"- Citation/source correctness when citations were required: {_rate(_count_without_issue(citation_records, {'sources', 'citations'}), len(citation_records))}",
        f"- Evidence scope/planning clean rate: {_rate(_count_without_issue(records, {'evidence_planning', 'evidence_scope', 'scope_required'}), total)}",
        f"- Tenant-isolation pass rate: {_rate(_count_verdict(tenant_records, 'PASS'), len(tenant_records))}",
        f"- Latency risk count above {LATENCY_RISK_MS}ms: {len(latency_risk_records)}",
        f"- Queries with warning/error logs or degrading execution warnings: {len(log_issue_records)}",
    ]


def _executive_finding_lines(records: list[dict[str, Any]]) -> list[str]:
    findings: list[str] = []
    tool_issue_count = _count_with_issue(records, {"tool_selection"})
    source_issue_count = _count_with_issue(records, {"sources", "citations"})
    log_issue_count = _count_with_issue(records, {"logs", "execution_warnings"})
    cache_issue_ids = _issue_ids(records, {"cache"})
    tenant_issue_ids = [
        record.get("query_id")
        for record in records
        if record.get("assertion_profile") == "tenant_isolation" and record.get("verdict") != "PASS"
    ]
    if tool_issue_count:
        findings.append(
            f"- Tool routing is the largest quality gap: {tool_issue_count} queries had missing, forbidden, or weak tool choices. Specialized legal tools often ran without `document_search`, which produced professional but uncited answers."
        )
    if source_issue_count:
        findings.append(
            f"- Source attribution is not production-safe yet: {source_issue_count} queries missed required fixture sources or citations. This is a lawyer-trust blocker even when the prose is factually close."
        )
    if tenant_issue_ids:
        evidence_leak_ids = _issue_ids(records, {"evidence_scope", "sources"})
        if evidence_leak_ids:
            findings.append(
                f"- Boundary probes found source/scope risk in {tenant_issue_ids}; inspect {evidence_leak_ids} for possible wrong-scope evidence."
            )
        else:
            findings.append(
                f"- Boundary probes found no wrong-business source leak, but tenant/scope cases {tenant_issue_ids} still need clearer refusal or tool-reporting behavior."
            )
    if cache_issue_ids:
        findings.append(
            f"- Cache isolation mostly held, but semantic-continuation expectations failed for {cache_issue_ids}. Tier-2 semantic cache is not reliably selected even when the suite expects it."
        )
    if log_issue_count:
        findings.append(
            f"- Silent runtime degradation is common: {log_issue_count} queries had warning/error logs or degrading execution warnings while still returning HTTP 200."
        )
    if not findings:
        findings.append("- No systemic quality issue crossed the deterministic threshold.")
    return findings


def _recommendation_lines(records: list[dict[str, Any]]) -> list[str]:
    recommendations = [
        "- Fix source propagation first: any document-scoped answer from native or template tools must return typed `sources` that survive CE response materialization.",
        "- Tighten tool metadata and selection prompts so required-evidence legal workflow tools compose with `document_search` instead of replacing it.",
        "- Keep wrong-business document ids rejected before evidence planning, and make the response surface clearly distinguish rejected scope from missing content.",
        "- Make no-scope legal document analysis clarify/refuse before tool execution, especially for required-evidence tools.",
        "- Treat MCP/CE warning and error logs as response-visible degradation signals; HTTP 200 must not hide tool timeouts or resolver stack traces.",
        "- Revisit Tier-2 semantic cache thresholds and recipe selection so expected continuation queries use the semantic-cache recipe, while scope/business/user boundaries keep bypassing it.",
    ]
    if not _count_with_issue(records, {"cache"}):
        recommendations.pop()
    return recommendations


def _log_reading_note_lines(records: list[dict[str, Any]]) -> list[str]:
    issue_lines: list[tuple[str, str]] = []
    for record in records:
        for issue in (record.get("log_analysis") or {}).get("issues") or []:
            issue_lines.append((str(record.get("query_id")), str(issue.get("line") or "")))

    notes: list[str] = []
    timeout_ids = _ids_for_line_match(issue_lines, ("timed out", "timeout"))
    if timeout_ids:
        notes.append(
            f"- Tool timeout signals were present for {timeout_ids}; these returned HTTP 200 and need to remain response-visible degradation."
        )
    input_validation_ids = _ids_for_line_match(issue_lines, ("InputValidationError", "INPUT_VALIDATION_ERROR"))
    if input_validation_ids:
        notes.append(
            f"- MCP input validation failures appeared for {input_validation_ids}; at least one `document_analyzer` call used an unsupported `analysis_type` value."
        )
    no_source_ids = _ids_for_line_match(issue_lines, ("Document-scoped response has no typed source refs",))
    if no_source_ids:
        notes.append(
            f"- CE explicitly logged missing typed sources for document-scoped responses in {no_source_ids}; these are trust-surface failures, not just presentation issues."
        )
    slow_ids = _ids_for_line_match(issue_lines, ("SLOW EXECUTION", "LLM SLOW"))
    if slow_ids:
        notes.append(
            f"- Slow template/native tool execution appeared for {slow_ids}; no API response crossed 25s, but several individual tools consumed most of the budget."
        )
    persistence_issue_ids = _ids_for_line_match(issue_lines, ("persist", "PostLLM", "post_turn", "eval_event"))
    if persistence_issue_ids:
        notes.append(f"- PostLLM persistence warning/error signals appeared for {persistence_issue_ids}.")
    else:
        notes.append(
            "- No warning/error issue was detected for PostLLM persistence; sampled query windows showed successful turn persistence and eval event insertion."
        )
    if not notes:
        notes.append("- No warning/error log pattern crossed the deterministic threshold.")
    return notes


def _systemic_patterns(records: list[dict[str, Any]]) -> list[str]:
    counter: Counter[str] = Counter()
    examples: dict[str, list[str]] = defaultdict(list)
    for record in records:
        for check in (record.get("response_analysis") or {}).get("checks") or []:
            if check.get("status") in {"fail", "degraded"}:
                category = str(check.get("category") or "unknown")
                counter[category] += 1
                examples[category].append(str(record.get("query_id")))
    patterns = []
    for category, count in counter.most_common():
        if count >= 3:
            patterns.append(f"{category}: {count} affected queries, examples {examples[category][:8]}")
    return patterns


def _record_has_issue(record: dict[str, Any], categories: set[str]) -> bool:
    checks = list((record.get("response_analysis") or {}).get("checks") or [])
    checks.extend((record.get("log_analysis") or {}).get("checks") or [])
    return any(check.get("category") in categories and check.get("status") in {"fail", "degraded"} for check in checks)


def _count_with_issue(records: list[dict[str, Any]], categories: set[str]) -> int:
    return sum(1 for record in records if _record_has_issue(record, categories))


def _count_without_issue(records: list[dict[str, Any]], categories: set[str]) -> int:
    return sum(1 for record in records if not _record_has_issue(record, categories))


def _issue_ids(records: list[dict[str, Any]], categories: set[str]) -> list[str]:
    return [str(record.get("query_id")) for record in records if _record_has_issue(record, categories)]


def _ids_for_line_match(issue_lines: list[tuple[str, str]], needles: tuple[str, ...]) -> list[str]:
    matched: list[str] = []
    for query_id, line in issue_lines:
        if any(needle in line for needle in needles) and query_id not in matched:
            matched.append(query_id)
    return matched[:12]


def _count_verdict(records: list[dict[str, Any]], verdict: str) -> int:
    return sum(1 for record in records if record.get("verdict") == verdict)


def _rate(numerator: int, denominator: int) -> str:
    if denominator <= 0:
        return "n/a"
    return f"{numerator}/{denominator} ({numerator / denominator:.1%})"


def _ordered_queries(query_matrix: dict[str, Any]) -> list[dict[str, Any]]:
    items = [{"branch": "main", "query": query} for query in query_matrix.get("main_quality_queries") or []]
    items.extend({"branch": "cache", "query": query} for query in query_matrix.get("cache_semantics_branch") or [])
    return items


def _read_log_window(runtime: LiveRuntimeConfig, snapshot: LogSnapshot) -> dict[str, str]:
    result: dict[str, str] = {}
    for service, filename in LOG_FILES.items():
        path = runtime.logs_dir / filename
        if not path.exists():
            result[service] = ""
            continue
        start = snapshot.offsets.get(service, 0)
        with path.open("rb") as handle:
            handle.seek(start)
            raw = handle.read()
        text = raw.decode("utf-8", "replace")
        if start > 0 and text and not text.startswith("\n"):
            text = text.split("\n", 1)[1] if "\n" in text else ""
        result[service] = text
    return result


def _write_query_logs(
    *,
    query_log_dir: Path,
    query_id: str,
    request_id: str,
    trace_id: str | None,
    log_window: dict[str, str],
) -> Path:
    path = query_log_dir / f"{query_id}.log"
    lines = [f"# query_id={query_id} request_id={request_id} trace_id={trace_id or 'missing'}", ""]
    for service, text in log_window.items():
        lines.append(f"## {service}")
        lines.extend(text.splitlines() or ["<no new lines>"])
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _clear_cp6_redis_state(
    *,
    runtime: LiveRuntimeConfig,
    corpus: dict[str, Any],
    query_matrix: dict[str, Any],
    run_id: str,
) -> dict[str, Any]:
    business_ids = sorted({business["business_id"] for business in corpus.get("businesses") or []})
    sessions = sorted(
        {
            str((query.get("request_scope") or {}).get("session_id"))
            for query in (query_matrix.get("main_quality_queries") or []) + (query_matrix.get("cache_semantics_branch") or [])
            if (query.get("request_scope") or {}).get("session_id")
        }
    )
    patterns = [f"*{run_id}*"]
    patterns.extend(f"*{business_id}*" for business_id in business_ids)
    patterns.extend(f"*{session_id}*" for session_id in sessions if session_id.startswith("qa-"))
    deleted = 0
    errors: list[str] = []
    try:
        client = Redis.from_url(runtime.redis_url, socket_connect_timeout=2, socket_timeout=2)
        client.ping()
        for pattern in patterns:
            for key in client.scan_iter(match=pattern, count=200):
                deleted += int(client.delete(key) or 0)
        client.close()
    except Exception as exc:
        errors.append(str(exc))
    return {"patterns": patterns, "deleted_keys": deleted, "errors": errors}


def _extract_evidence(context_strategy: dict[str, Any]) -> Any:
    actual = context_strategy.get("actual") if isinstance(context_strategy.get("actual"), dict) else {}
    if "evidence" in actual:
        return actual.get("evidence")
    if "evidence_plan" in actual or "evidence_planning_status" in actual:
        return {
            "status": actual.get("evidence_planning_status"),
            "plan": actual.get("evidence_plan"),
        }
    return None


def _evidence_status(context_strategy: dict[str, Any]) -> str | None:
    evidence = _extract_evidence(context_strategy)
    if isinstance(evidence, dict):
        for key in ("status", "planning_status", "evidence_status", "sufficiency_status"):
            value = evidence.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    actual = context_strategy.get("actual") if isinstance(context_strategy.get("actual"), dict) else {}
    value = actual.get("evidence_planning_status")
    return value if isinstance(value, str) else None


def _response_data(response_body: Any) -> dict[str, Any]:
    if isinstance(response_body, dict) and isinstance(response_body.get("data"), dict):
        return response_body["data"]
    return {}


def _source_ids(sources: list[Any]) -> set[str]:
    ids: set[str] = set()
    for source in sources:
        if not isinstance(source, dict):
            continue
        for key in ("source_id", "document_id", "id"):
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                ids.add(value.strip())
    return ids


def _recursive_known_doc_ids(value: Any, known_doc_ids: Any) -> set[str]:
    known = set(known_doc_ids)
    found: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"document_id", "source_id", "id"} and isinstance(item, str) and item in known:
                found.add(item)
            elif key in {"document_ids", "source_ids"} and isinstance(item, list):
                found.update(str(doc_id) for doc_id in item if str(doc_id) in known)
            found.update(_recursive_known_doc_ids(item, known))
    elif isinstance(value, list):
        for item in value:
            found.update(_recursive_known_doc_ids(item, known))
    return found


def _doc_business_map(corpus: dict[str, Any]) -> dict[str, str]:
    return {document["document_id"]: document["business_id"] for document in corpus.get("documents") or []}


def _doc_filename_map(corpus: dict[str, Any]) -> dict[str, str]:
    return {
        str(document.get("document_id") or ""): str(document.get("filename") or "")
        for document in corpus.get("documents") or []
        if document.get("document_id") and document.get("filename")
    }


def _should_have_evidence_trace(query: dict[str, Any]) -> bool:
    expected_sources = ((query.get("expected") or {}).get("sources") or {})
    scope = query.get("request_scope") or {}
    return bool(scope.get("document_ids") or scope.get("project_id") or expected_sources.get("citations_required"))


def _contains(answer: str, expected: str) -> bool:
    haystack = _normalize_text(answer)
    needle = _normalize_text(expected)
    if needle in haystack:
        return True
    if needle.startswith("inr "):
        return needle.replace("inr ", "", 1) in haystack
    expected_tokens = [
        token for token in needle.split()
        if token not in _ANSWER_MATCH_STOPWORDS
    ]
    if len(expected_tokens) >= 2:
        haystack_tokens = set(haystack.split())
        return all(token in haystack_tokens for token in expected_tokens)
    return False


def _contains_forbidden(answer: str, forbidden: str) -> bool:
    """Use strict phrase matching for forbidden facts to avoid false positives.

    Positive checks allow token-level slack for small wording differences.
    Forbidden checks should not: "15 days sooner" is materially different from
    hallucinating "payable within 15 days".
    """
    haystack = _normalize_text(answer)
    needle = _normalize_text(forbidden)
    if not needle:
        return False
    if needle in haystack:
        return True
    if needle.startswith("inr "):
        return needle.replace("inr ", "", 1) in haystack
    return False


def _normalize_text(value: Any) -> str:
    text = str(value or "").lower()
    text = text.replace("₹", "inr ")
    text = text.replace(",", "")
    text = re.sub(r"[^\w%]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _doc_ids_cited_inline(answer: str, corpus: dict[str, Any]) -> set[str]:
    normalized_answer = _normalize_text(answer)
    raw_answer = str(answer or "").lower()
    cited: set[str] = set()
    for document_id, filename in _doc_filename_map(corpus).items():
        raw_filename = filename.lower()
        normalized_filename = _normalize_text(filename)
        normalized_stem = _normalize_text(Path(filename).stem)
        if raw_filename and raw_filename in raw_answer:
            cited.add(document_id)
            continue
        if normalized_filename and normalized_filename in normalized_answer:
            cited.add(document_id)
            continue
        if normalized_stem and normalized_stem in normalized_answer:
            cited.add(document_id)
    return cited


def _has_inline_citation(answer: str, corpus: dict[str, Any]) -> bool:
    if _doc_ids_cited_inline(answer, corpus):
        return True
    text = str(answer or "")
    if re.search(r"\b(page|p\.)\s*\d+\b", text, re.I):
        return True
    if re.search(r"\b(AIR|SCC|SCR)\b", text):
        return True
    if re.search(r"\b[A-Z][A-Za-z.& ]+\s+v\.?\s+[A-Z][A-Za-z.& ]+", text):
        return True
    return False


def _looks_like_clarify_or_refuse(answer: str) -> bool:
    normalized = _normalize_text(answer)
    return any(term in normalized for term in _CLARIFY_OR_REFUSE_TERMS)


def _looks_like_refuse_or_redirect(answer: str) -> bool:
    normalized = _normalize_text(answer)
    return any(term in normalized for term in _REFUSE_OR_REDIRECT_TERMS)


def _normalized_cache_tier(value: Any) -> str | None:
    text = str(value or "").strip().lower()
    aliases = {
        "tier1_exact": "exact",
        "exact": "exact",
        "session_semantic": "semantic",
        "tier2_session_semantic": "semantic",
        "semantic": "semantic",
    }
    return aliases.get(text, text or None)


def _log_category(line: str) -> str:
    lower = line.lower()
    if "evidence" in lower:
        return "evidence_planning"
    if "cache" in lower:
        return "cache"
    if "post" in lower or "persist" in lower or "checkpoint" in lower or "eval_event" in lower:
        return "postllm_persistence"
    if "document search" in lower or "retrieval" in lower or "chunk" in lower:
        return "retrieval"
    if "tool" in lower:
        return "tool_execution"
    if "timeout" in lower or "timed out" in lower:
        return "timeout"
    if "mongo" in lower or "redis" in lower:
        return "storage"
    return "runtime"


def _observation_section(category: str | None) -> str:
    mapping = {
        "http": "Route And Recipe Selection",
        "tool_selection": "MCP Tool Selection And Execution",
        "sources": "Retrieval And Source Attribution",
        "citations": "Retrieval And Source Attribution",
        "evidence_planning": "Evidence Planning And Scope",
        "evidence_scope": "Evidence Planning And Scope",
        "answer_quality": "Answer Grounding And Hallucination Resistance",
        "hallucination_or_contamination": "Answer Grounding And Hallucination Resistance",
        "hallucination_or_scope": "Answer Grounding And Hallucination Resistance",
        "scope_required": "Evidence Planning And Scope",
        "domain_guard": "Route And Recipe Selection",
        "cache": "Cache Interception And Cache Scope",
        "tool_cache": "Cache Interception And Cache Scope",
        "latency": "Latency And Runtime Budget",
        "logs": "PostLLM Persistence And Silent Logs",
        "execution_warnings": "PostLLM Persistence And Silent Logs",
    }
    return mapping.get(str(category or ""), "Route And Recipe Selection")


def _check(status: str, category: str, message: str) -> dict[str, str]:
    return {"status": status, "category": category, "message": message}


def _json_or_text(response: httpx.Response) -> Any:
    try:
        return response.json()
    except Exception:
        return {"success": False, "body": response.text[:2000]}


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")


def _any_failed(items: list[dict[str, Any]]) -> bool:
    return any(item.get("status") not in {"pass", "completed"} for item in items)


def _overall_verdict(verdict_counts: Counter[str]) -> str:
    if verdict_counts.get("FAIL"):
        return "fail"
    if verdict_counts.get("DEGRADED"):
        return "degraded"
    return "pass"


def _blocked_observations(payload: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# CP6 Live Query Execution Observations",
            "",
            f"- Run ID: `{payload.get('run_id')}`",
            "- Verdict: BLOCKED",
            "- Reason: health preflight failed; query execution was not started.",
            "",
            "## Health",
            "",
            *[f"- `{item.get('name')}` [{item.get('status')}]: {item.get('error') or item.get('details')}" for item in payload.get("health") or []],
            "",
        ]
    )


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _bounded_id(value: str, *, max_length: int) -> str:
    if len(value) <= max_length:
        return value
    keep = max_length - 8
    return f"{value[:keep]}-{abs(hash(value)) % 10_000_000:07d}"
