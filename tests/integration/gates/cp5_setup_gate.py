"""Checkpoint 5 live setup and retrieval-readiness gate."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from tests.integration.live.ce_mcp_smoke import run_ce_document_search_smokes
from tests.integration.runtime.harness_config import IntegrationConfig
from tests.integration.fixture_generation.pdf_documents import generate_fixture_documents
from tests.integration.live.file_processing_ingestion import prepare_local_raw_uploads, process_documents_via_fp
from tests.integration.live.readiness_probes import (
    check_service_health,
    run_vector_probes,
    verify_document_readiness,
    verify_known_phrases,
    verify_tenant_chunk_integrity,
    verify_vector_index,
)
from tests.integration.live.qa_state import cleanup_live_state, seed_fixture_state
from tests.integration.analysis.logs import analyze_logs_since, capture_log_snapshot
from tests.integration.contracts.models import ValidationReport
from tests.integration.reporting.writers import write_cp5_report
from tests.integration.runtime.environment import LiveRuntimeConfig
from tests.integration.contracts.cleanup_plan import build_scoped_cleanup_plan


def run_cp5_live_gate(
    *,
    config: IntegrationConfig,
    corpus: dict[str, Any],
    query_matrix: dict[str, Any],
    validation_report: ValidationReport,
    execute_live: bool,
) -> dict[str, Any]:
    if not execute_live:
        raise ValueError("CP5 live gate requires --execute-live to mutate QA fixture state")

    runtime = LiveRuntimeConfig.from_environment(config)
    started_at = _now_iso()
    log_snapshot = capture_log_snapshot(runtime)
    cleanup_plan = build_scoped_cleanup_plan(corpus, run_id=config.run_id, generated_dir=config.run_generated_dir)
    payload: dict[str, Any] = {
        "run_id": config.run_id,
        "phase": "cp5",
        "started_at": started_at,
        "runtime": runtime.public_dict(),
        "validation": validation_report.to_dict(),
        "cleanup_plan": cleanup_plan,
    }

    try:
        health = [probe.to_dict() for probe in check_service_health(runtime)]
        payload["health"] = health
        if _any_failed(health):
            payload["verdict"] = "fail"
            payload["finished_at"] = _now_iso()
            payload["log_analysis"] = analyze_logs_since(runtime, log_snapshot).to_dict()
            payload["reports"] = write_cp5_report(config.run_report_dir, payload)
            return payload

        cleanup_result = cleanup_live_state(
            runtime=runtime,
            cleanup_plan=cleanup_plan,
            generated_root=config.generated_root,
        )
        payload["cleanup"] = cleanup_result.to_dict()

        fixtures = generate_fixture_documents(
            corpus,
            run_id=config.run_id,
            output_dir=config.run_generated_dir,
            dry_run=False,
        )
        payload["fixture_generation"] = fixtures.to_dict()

        seed_result = seed_fixture_state(
            runtime=runtime,
            corpus=corpus,
            query_matrix=query_matrix,
            fixtures=fixtures,
            run_id=config.run_id,
        )
        payload["seed"] = seed_result.to_dict()

        uploads = prepare_local_raw_uploads(fixtures, runtime)
        payload["raw_uploads"] = [upload.to_dict() for upload in uploads]

        fp_results = process_documents_via_fp(
            corpus=corpus,
            query_matrix=query_matrix,
            uploads=uploads,
            runtime=runtime,
        )
        payload["fp_ingestion"] = [result.to_dict() for result in fp_results]

        payload["document_readiness"] = [
            probe.to_dict() for probe in verify_document_readiness(runtime=runtime, corpus=corpus)
        ]
        payload["known_phrase_probes"] = [
            probe.to_dict() for probe in verify_known_phrases(runtime=runtime, corpus=corpus)
        ]
        payload["tenant_chunk_integrity"] = verify_tenant_chunk_integrity(runtime=runtime, corpus=corpus).to_dict()
        payload["vector_index"] = verify_vector_index(runtime).to_dict()
        payload["vector_probes"] = [probe.to_dict() for probe in run_vector_probes(runtime=runtime, corpus=corpus)]
        payload["ce_smoke_probes"] = [
            probe.to_dict()
            for probe in run_ce_document_search_smokes(
                runtime=runtime,
                query_matrix=query_matrix,
                corpus=corpus,
                run_id=config.run_id,
            )
        ]
        payload["log_analysis"] = analyze_logs_since(runtime, log_snapshot).to_dict()
        payload["verdict"] = _verdict(payload)
    except Exception as exc:
        payload["verdict"] = "fail"
        payload["fatal_error"] = str(exc)
        payload["log_analysis"] = analyze_logs_since(runtime, log_snapshot).to_dict()

    payload["finished_at"] = _now_iso()
    payload["reports"] = write_cp5_report(config.run_report_dir, payload)
    return payload


def _verdict(payload: dict[str, Any]) -> str:
    probe_sections = [
        payload.get("health") or [],
        payload.get("document_readiness") or [],
        payload.get("known_phrase_probes") or [],
        [payload.get("tenant_chunk_integrity") or {}],
        [payload.get("vector_index") or {}],
        payload.get("vector_probes") or [],
        payload.get("ce_smoke_probes") or [],
    ]
    for section in probe_sections:
        if _any_failed(section):
            return "fail"
    fp_results = payload.get("fp_ingestion") or []
    if any(result.get("status") != "completed" for result in fp_results):
        return "fail"
    log_issues = (payload.get("log_analysis") or {}).get("issues") or []
    if any(issue.get("severity") == "error" for issue in log_issues):
        return "degraded"
    if any(issue.get("severity") == "warning" for issue in log_issues):
        return "degraded"
    ce_smokes = payload.get("ce_smoke_probes") or []
    if any((probe.get("details") or {}).get("latency_risk") for probe in ce_smokes):
        return "degraded"
    return "pass"


def _any_failed(items: list[dict[str, Any]]) -> bool:
    return any(item.get("status") not in {"pass", "completed"} for item in items)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
