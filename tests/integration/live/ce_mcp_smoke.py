"""Small live CE smoke probes used by the CP5 setup gate."""

from __future__ import annotations

from typing import Any
import time

import httpx

from tests.integration.live.readiness_probes import ProbeResult
from tests.integration.runtime.environment import LiveRuntimeConfig


SMOKE_QUERY_IDS = ("Q001", "Q007", "Q012")
LATENCY_RISK_MS = 25_000
LATENCY_FAIL_MS = 30_000


def run_ce_document_search_smokes(
    *,
    runtime: LiveRuntimeConfig,
    query_matrix: dict[str, Any],
    corpus: dict[str, Any] | None = None,
    run_id: str,
) -> list[ProbeResult]:
    """Run a tiny CE->MCP document-search smoke set without judging answer quality."""

    queries_by_id = {query["id"]: query for query in query_matrix.get("main_quality_queries") or []}
    smoke_queries: list[dict[str, Any]] = []
    for query_id in SMOKE_QUERY_IDS:
        query = queries_by_id.get(query_id)
        if query:
            smoke_queries.append(query)
        else:
            smoke_queries.append(
                {
                    "id": query_id,
                    "missing": True,
                    "query": "",
                    "request_scope": {},
                    "expected": {"sources": {"must_include_document_ids": []}},
                }
            )
    smoke_queries.extend((corpus or {}).get("cp5_ce_smoke_queries") or [])
    results: list[ProbeResult] = []
    with httpx.Client(timeout=LATENCY_FAIL_MS / 1000 + 5.0) as client:
        for query in smoke_queries:
            query_id = query.get("id")
            if query.get("missing"):
                results.append(
                    ProbeResult(
                        name=f"ce_smoke.{query_id}",
                        status="fail",
                        error=f"Smoke query {query_id} is missing from the query matrix",
                    )
                )
                continue
            request_body = build_ce_smoke_request(query=query, query_matrix=query_matrix, run_id=run_id)
            started = time.perf_counter()
            try:
                response = client.post(
                    f"{runtime.ce_url}/v1/context-engine",
                    json=request_body,
                    headers=runtime.ce_headers,
                )
                duration_ms = int((time.perf_counter() - started) * 1000)
                body = _json_or_text(response)
                results.append(_evaluate_ce_smoke(query=query, response_body=body, status_code=response.status_code, duration_ms=duration_ms))
            except Exception as exc:
                duration_ms = int((time.perf_counter() - started) * 1000)
                results.append(
                    ProbeResult(
                        name=f"ce_smoke.{query_id}",
                        status="fail",
                        details={
                            "duration_ms": duration_ms,
                            "response_time_fail_ms": LATENCY_FAIL_MS,
                            "response_time_risk_ms": LATENCY_RISK_MS,
                        },
                        error=str(exc),
                    )
                )
    return results


def build_ce_smoke_request(*, query: dict[str, Any], query_matrix: dict[str, Any], run_id: str) -> dict[str, Any]:
    scope = query.get("request_scope") or {}
    business_id = scope.get("business_id") or query_matrix.get("defaults", {}).get("primary_business_id")
    user_id = (
        query.get("user_id")
        or (query_matrix.get("defaults", {}).get("user_ids_by_business") or {}).get(business_id)
        or f"{business_id}-qa-user"
    )
    filters: dict[str, Any] = {}
    if scope.get("project_id"):
        filters["project_id"] = scope["project_id"]
    if scope.get("document_ids"):
        filters["document_ids"] = list(scope["document_ids"])
    if scope.get("document_id"):
        filters["document_id"] = scope["document_id"]
    return {
        "request_id": _bounded_id(f"cp5-{run_id}-{query['id']}", max_length=100),
        "business_id": business_id,
        "domain": "legal",
        "tier": "enterprise",
        "user_id": user_id,
        "session_id": _bounded_id(f"{run_id}-cp5-smoke-{query['id']}", max_length=100),
        "query": query["query"],
        "active_tools": ["document_search"],
        "filters": filters,
        "metadata": {
            "suite_id": query_matrix.get("suite_id"),
            "run_id": run_id,
            "checkpoint": "cp5_live_setup_gate",
            "query_id": query["id"],
            "execution_policy": {
                "allowed_tools": ["document_search"],
                "cache_write": False,
                "max_tool_calls": 2,
                "must_cite": True,
                "skip_cache": True,
            },
        },
        "response_mode": "summary",
        "debug": False,
    }


def _evaluate_ce_smoke(*, query: dict[str, Any], response_body: Any, status_code: int, duration_ms: int) -> ProbeResult:
    expected_documents = set(
        ((query.get("expected") or {}).get("sources") or {}).get("must_include_document_ids") or []
    )
    data = response_body.get("data") if isinstance(response_body, dict) else {}
    data = data if isinstance(data, dict) else {}
    tools_used = data.get("tools_used") if isinstance(data.get("tools_used"), list) else []
    sources = data.get("sources") if isinstance(data.get("sources"), list) else []
    source_ids = _source_ids(sources)
    source_ok = bool(expected_documents) and expected_documents.issubset(source_ids)
    tool_ok = "document_search" in tools_used
    http_ok = status_code < 400 and bool(response_body.get("success")) if isinstance(response_body, dict) else False
    answer_present = bool(str(data.get("response") or "").strip())
    latency_ok = duration_ms <= LATENCY_FAIL_MS
    ok = http_ok and tool_ok and source_ok and answer_present and latency_ok
    details = {
        "query_id": query.get("id"),
        "status_code": status_code,
        "duration_ms": duration_ms,
        "response_time_fail_ms": LATENCY_FAIL_MS,
        "response_time_risk_ms": LATENCY_RISK_MS,
        "latency_risk": LATENCY_RISK_MS < duration_ms <= LATENCY_FAIL_MS,
        "tools_used": tools_used,
        "expected_document_ids": sorted(expected_documents),
        "source_document_ids": sorted(source_ids),
        "source_count": len(sources),
        "evidence": _extract_evidence(data.get("context_strategy")),
        "execution_warnings": data.get("execution_warnings") or [],
    }
    errors: list[str] = []
    if not http_ok:
        errors.append(f"CE returned status {status_code} or success=false")
    if not tool_ok:
        errors.append("document_search was not reported in tools_used")
    if not source_ok:
        errors.append("expected document was not present in sources")
    if not answer_present:
        errors.append("CE response text was empty")
    if not latency_ok:
        errors.append(f"response time exceeded {LATENCY_FAIL_MS}ms")
    return ProbeResult(
        name=f"ce_smoke.{query.get('id')}",
        status="pass" if ok else "fail",
        details=details,
        error="; ".join(errors) if errors else None,
    )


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


def _extract_evidence(context_strategy: Any) -> Any:
    if not isinstance(context_strategy, dict):
        return None
    actual = context_strategy.get("actual")
    if isinstance(actual, dict):
        return actual.get("evidence")
    return None


def _json_or_text(response: httpx.Response) -> Any:
    try:
        return response.json()
    except Exception:
        return {"success": False, "body": response.text[:1000]}


def _bounded_id(value: str, *, max_length: int) -> str:
    if len(value) <= max_length:
        return value
    keep = max_length - 8
    return f"{value[:keep]}-{abs(hash(value)) % 10_000_000:07d}"
