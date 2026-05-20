"""Report writers for integration harness phases."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_cp5_report(report_dir: Path, payload: dict[str, Any]) -> dict[str, str]:
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "cp5_live_setup_gate.json"
    md_path = report_dir / "CP5_LIVE_SETUP_GATE.md"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    md_path.write_text(_markdown_report(payload), encoding="utf-8")
    return {"json": str(json_path), "markdown": str(md_path)}


def _markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        "# CP5 Live Setup Gate",
        "",
        f"- Run ID: `{payload.get('run_id')}`",
        f"- Verdict: **{payload.get('verdict', 'unknown').upper()}**",
        f"- Started: {payload.get('started_at')}",
        f"- Finished: {payload.get('finished_at')}",
        "",
        "## Gate Summary",
        "",
    ]
    for name, section in _summary_sections(payload).items():
        lines.append(f"- {name}: {section}")
    lines.extend(["", "## Failed Or Degraded Probes", ""])
    failures = _failed_probes(payload)
    if failures:
        for probe in failures:
            lines.append(f"- `{probe.get('name')}` [{probe.get('status')}]: {probe.get('error') or 'see JSON details'}")
    else:
        lines.append("- None.")
    lines.extend(["", "## Log Issues", ""])
    log_issues = ((payload.get("log_analysis") or {}).get("issues") or [])
    if log_issues:
        for issue in log_issues[:30]:
            lines.append(f"- `{issue.get('service')}` [{issue.get('severity')}]: {issue.get('line')}")
    else:
        lines.append("- None detected in scanned window.")
    lines.extend(["", "## Quality Observations", ""])
    observations = _quality_observations(payload)
    if observations:
        lines.extend(f"- {observation}" for observation in observations)
    else:
        lines.append("- None.")
    lines.extend(["", "## Next Checkpoint Notes", ""])
    if payload.get("verdict") == "pass":
        lines.append("- CP5 passed the setup gate. CP6 can run the 64-query CE quality matrix after approval.")
    else:
        lines.append("- Fix failed CP5 probes before running CP6, otherwise query-quality failures may be retrieval/index setup noise.")
    lines.append("")
    return "\n".join(lines)


def _summary_sections(payload: dict[str, Any]) -> dict[str, str]:
    readiness = payload.get("document_readiness") or []
    phrases = payload.get("known_phrase_probes") or []
    tenant_integrity = payload.get("tenant_chunk_integrity") or {}
    vector = payload.get("vector_probes") or []
    ce_smokes = payload.get("ce_smoke_probes") or []
    fp_results = payload.get("fp_ingestion") or []
    return {
        "Validation": _ok_text((payload.get("validation") or {}).get("ok")),
        "FP ingestion": f"{_count_status(fp_results, 'completed', key='status')}/{len(fp_results)} completed",
        "Document readiness": f"{_count_status(readiness, 'pass')}/{len(readiness)} passed",
        "Known phrases": f"{_count_status(phrases, 'pass')}/{len(phrases)} passed",
        "Tenant chunk integrity": tenant_integrity.get("status", "missing"),
        "Vector probes": f"{_count_status(vector, 'pass')}/{len(vector)} passed",
        "CE->MCP smoke": f"{_count_status(ce_smokes, 'pass')}/{len(ce_smokes)} passed",
    }


def _failed_probes(payload: dict[str, Any]) -> list[dict[str, Any]]:
    probes: list[dict[str, Any]] = []
    for key in (
        "health",
        "document_readiness",
        "known_phrase_probes",
        "tenant_chunk_integrity",
        "vector_index",
        "vector_probes",
        "ce_smoke_probes",
    ):
        value = payload.get(key)
        if isinstance(value, list):
            probes.extend(item for item in value if item.get("status") not in {"pass", "completed"})
        elif isinstance(value, dict) and value.get("status") != "pass":
            probes.append(value)
    return probes


def _quality_observations(payload: dict[str, Any]) -> list[str]:
    observations: list[str] = []
    phrase_probes = payload.get("known_phrase_probes") or []
    missing_pages = [
        probe
        for probe in phrase_probes
        if (((probe.get("details") or {}).get("matched_chunk") or {}).get("page_number") is None)
    ]
    if missing_pages:
        observations.append(
            f"{len(missing_pages)}/{len(phrase_probes)} known-phrase matches have no chunk page_number. "
            "Retrieval is healthy, but CP6 citation/page attribution may be weaker until FP page mapping is improved."
        )
    ce_smokes = payload.get("ce_smoke_probes") or []
    missing_evidence_trace = [
        probe for probe in ce_smokes if (probe.get("details") or {}).get("evidence") is None
    ]
    if missing_evidence_trace:
        observations.append(
            f"{len(missing_evidence_trace)}/{len(ce_smokes)} CE smoke responses did not expose context_strategy.actual.evidence. "
            "CP6 should keep checking this response trace contract."
        )
    notices = [
        issue
        for issue in ((payload.get("log_analysis") or {}).get("issues") or [])
        if issue.get("severity") == "notice"
    ]
    if notices:
        observations.append(f"{len(notices)} non-gating log notice(s) were captured for follow-up hygiene.")
    return observations


def _count_status(items: list[dict[str, Any]], expected: str, *, key: str = "status") -> int:
    return sum(1 for item in items if item.get(key) == expected)


def _ok_text(value: Any) -> str:
    return "pass" if value else "fail"
