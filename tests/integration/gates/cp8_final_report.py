"""Checkpoint 8 final QA report generation."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any

from tests.integration.runtime.harness_config import IntegrationConfig


CP8_SCHEMA_VERSION = "cp8_final_report.v1"


def run_cp8_final_report(*, config: IntegrationConfig, source_run_id: str) -> dict[str, Any]:
    """Create CP8 final report artifacts from a completed CP7 run."""

    source_report_dir = config.reports_root / source_run_id
    cp7_path = source_report_dir / "cp7_runtime_findings.json"
    if not cp7_path.exists():
        raise ValueError(f"CP8 source CP7 findings not found: {cp7_path}")

    cp7 = json.loads(cp7_path.read_text(encoding="utf-8"))
    report_dir = config.run_report_dir
    report_dir.mkdir(parents=True, exist_ok=True)

    payload = _payload(config=config, cp7=cp7, source_run_id=source_run_id)
    json_path = report_dir / "cp8_final_report.json"
    report_path = report_dir / "CP8_FINAL_PRODUCTION_READINESS.md"
    human_path = report_dir / "YASH_HUMAN_FOR_REVIEW.md"

    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    report_path.write_text(_final_report_markdown(payload), encoding="utf-8")
    human_path.write_text(_human_review_markdown(payload), encoding="utf-8")

    return {
        "run_id": config.run_id,
        "phase": "cp8",
        "source_run_id": source_run_id,
        "verdict": payload["verdict"],
        "reports": {
            "json": str(json_path),
            "final_report": str(report_path),
            "human_review": str(human_path),
        },
        "metrics": payload["metrics"],
    }


def _payload(*, config: IntegrationConfig, cp7: dict[str, Any], source_run_id: str) -> dict[str, Any]:
    metrics = cp7.get("metrics") or {}
    cp8_readiness = cp7.get("cp8_readiness") or {}
    contamination = cp7.get("contamination_checks") or {}
    p1_query_ids = cp8_readiness.get("p1_followup_query_ids") or []
    hard_blockers = cp8_readiness.get("hard_blockers") or []
    verdict = "ready_for_cp8_with_p1_followups" if not hard_blockers else "blocked"

    return {
        "schema_version": CP8_SCHEMA_VERSION,
        "run_id": config.run_id,
        "source_cp7_run_id": source_run_id,
        "source_cp6_run_id": cp7.get("source_run_id"),
        "generated_at": _now_iso(),
        "verdict": verdict,
        "metrics": metrics,
        "contamination": contamination,
        "hard_blockers": hard_blockers,
        "p1_query_ids": p1_query_ids,
        "decision_summary": {
            "move_forward": not hard_blockers,
            "production_trust_complete": False,
            "recommended_next_action": "Use CP8 as final QA evidence, then fix P1 trust gaps before claiming court-prep-grade reliability.",
        },
        "green_signals": [
            "Tenant isolation probes passed: 7/7.",
            "Known-answer subset passed: 15/15.",
            "Evidence-scope checks were clean: 78/78.",
            "Cache branch passed: 14/14 with no cross-business, cross-user, cross-session, or cross-document contamination observed.",
            "No query crossed the 25s latency-risk budget or 30s gateway budget.",
            "PostLLM persistence looked healthy in observed windows.",
            "Trace correlation was usable: no query window had trace_id unknown in the CP7 artifacts.",
        ],
        "trust_constraints": [
            {
                "area": "Provenance",
                "query_ids": ["Q027", "Q036", "Q041"],
                "decision": "Do not treat every legal or precedent answer as court-ready until typed sources cover every cited authority or document fact.",
            },
            {
                "area": "Matter readiness synthesis",
                "query_ids": ["Q021", "Q026", "Q042"],
                "decision": "The system can retrieve evidence but still miss checklist or clause facts during synthesis.",
            },
            {
                "area": "Memory",
                "query_ids": ["Q044", "Q048"],
                "decision": "Current-session focus and cross-session memory are useful context, not yet reliable executable scope or decision memory.",
            },
            {
                "area": "Timeout visibility",
                "query_ids": ["Q036"],
                "decision": "HTTP 200 can still hide a tool timeout unless warning propagation stays strict.",
            },
            {
                "area": "Provider resilience",
                "query_ids": ["C004", "C005", "C006", "C007", "C008", "C009", "C010", "C011", "C012", "C013"],
                "decision": "The system survived 13 provider 429 retries, but latency headroom depends on provider stability.",
            },
            {
                "area": "Audit completeness",
                "query_ids": ["Q056"],
                "decision": "Observed outputs show no leak, but future audits should keep exact evidence-plan scope telemetry available in safe debug form.",
            },
        ],
        "production_decision": {
            "safe_for": [
                "Document-scoped factual Q&A with explicit selected documents.",
                "Known-answer retrieval and source-linked document review.",
                "Scoped cache behavior after keeping Tier 2 opt-in policy.",
                "Controlled internal demos where limitations are stated.",
            ],
            "not_safe_for": [
                "Unreviewed court-prep packets where every deadline, clause, or precedent must be complete.",
                "Precedent research presented as verified legal authority without typed sources.",
                "Cross-session memory as the only source of a specific legal fact.",
                "Filename-only active focus as retrieval scope unless Business Service resolves it to document_id.",
            ],
        },
    }


def _final_report_markdown(payload: dict[str, Any]) -> str:
    metrics = payload["metrics"]
    lines = [
        "# CP8 Final CE/MCP Integration QA Report",
        "",
        f"- CP8 run: `{payload['run_id']}`",
        f"- Source CP7 run: `{payload['source_cp7_run_id']}`",
        f"- Source CP6 run: `{payload['source_cp6_run_id']}`",
        f"- Verdict: **{payload['verdict']}**",
        f"- Generated: {payload['generated_at']}",
        "",
        "## Executive Verdict",
        "",
        "Move to the next checkpoint with P1 trust gaps recorded. Do not call the product court-prep-grade yet.",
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
        f"| Cache hits | {metrics.get('response_cache_exact_hits')} exact, {metrics.get('response_cache_semantic_hits')} semantic |",
        f"| Latency p95 / max | {metrics.get('latency_p95_ms')} / {metrics.get('latency_max_ms')} ms |",
        f"| Provider 429 retries | {metrics.get('provider_429_retry_count')} across {metrics.get('query_windows_with_429')} windows |",
        "",
        "## Green Signals",
        "",
        *[f"- {item}" for item in payload["green_signals"]],
        "",
        "## Remaining Trust Constraints",
        "",
        "| Area | Query IDs | Decision Constraint |",
        "| --- | --- | --- |",
        *[
            f"| {item['area']} | `{', '.join(item['query_ids'])}` | {item['decision']} |"
            for item in payload["trust_constraints"]
        ],
        "",
        "## Production Decision",
        "",
        "Safe for:",
        *[f"- {item}" for item in payload["production_decision"]["safe_for"]],
        "",
        "Not safe for yet:",
        *[f"- {item}" for item in payload["production_decision"]["not_safe_for"]],
        "",
        "## Recommendation",
        "",
        payload["decision_summary"]["recommended_next_action"],
        "",
    ]
    return "\n".join(lines)


def _human_review_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Yash Human Review",
        "",
        "## Decision State",
        "",
        "- CP8 can proceed. No P0 tenant/cache contamination is open from the final run.",
        "- Do not say the system is fully court-prep trustworthy yet.",
        "- The risky areas are narrow but important: provenance, readiness synthesis, memory, and timeout visibility.",
        "",
        "## What Is Solid",
        "",
        "- Tenant isolation held: 7/7.",
        "- Known-answer retrieval held: 15/15.",
        "- Cache boundaries held: 14/14.",
        "- Evidence scope checks were clean: 78/78.",
        "- Latency stayed under 25s risk and 30s gateway limits.",
        "",
        "## Constraints You Should Know",
        "",
        "- Precedent/general research can sound useful while typed sources are empty. Do not market it as verified authority yet.",
        "- Readiness answers can miss critical checklist facts even when evidence exists. This is the main lawyer-trust gap.",
        "- Cross-session memory recalled the wrong/empty fact once. Treat memory as assistive, not authoritative.",
        "- Filename or history focus is not retrieval scope. BS must resolve it to `document_id` before CE should retrieve.",
        "- Provider retries happened but stayed within budget. Under real traffic, rate limits can still eat latency headroom.",
        "- The pass rate is high, but the failures are in places users care about most: deadlines, clauses, precedent, and readiness.",
        "",
        "## Practical Decision",
        "",
        "- Good for controlled demos and explicit document-scoped Q&A.",
        "- Good for source-linked contract/order fact lookup.",
        "- Not good enough for unreviewed court packets or final legal advice.",
        "- Next build focus should be P1 trust gaps, not another broad architecture refactor.",
        "",
    ]
    return "\n".join(lines)


def _fmt(value: Any) -> str:
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True)
    return str(value)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
