"""CLI entrypoint for the CE/MCP integration harness."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from tests.integration.runtime.harness_config import IntegrationConfig, validate_run_id
from tests.integration.gates.cp5_setup_gate import run_cp5_live_gate
from tests.integration.gates.cp6_query_matrix import run_cp6_live_execution
from tests.integration.gates.cp7_runtime_analysis import run_cp7_runtime_analysis
from tests.integration.gates.cp8_final_report import run_cp8_final_report
from tests.integration.fixture_generation.pdf_documents import generate_fixture_documents
from tests.integration.manifests.io import load_json_file
from tests.integration.contracts.cleanup_plan import build_scoped_cleanup_plan
from tests.integration.manifests.validation import validate_manifests


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    phase = "validate" if args.validate_only else args.phase
    try:
        config = IntegrationConfig.from_defaults(run_id=args.run_id)
    except ValueError as exc:
        parser.error(str(exc))
    if args.corpus_manifest:
        config = _replace(config, corpus_manifest_path=Path(args.corpus_manifest))
    if args.query_matrix:
        config = _replace(config, query_matrix_path=Path(args.query_matrix))
    if args.generated_root:
        config = _replace(config, generated_root=Path(args.generated_root))

    corpus = load_json_file(config.corpus_manifest_path)
    query_matrix = load_json_file(config.query_matrix_path)
    validation_report = validate_manifests(corpus, query_matrix)
    payload: dict[str, Any] = {"run_id": config.run_id, "phase": phase, "validation": validation_report.to_dict()}
    if not args.print_json:
        _print_validation(validation_report)
    if validation_report.errors:
        _emit_json_if_requested(payload, as_json=args.print_json)
        return 1
    if phase == "validate":
        _emit_json_if_requested(payload, as_json=args.print_json)
        return 0

    cleanup_plan = build_scoped_cleanup_plan(corpus, run_id=config.run_id, generated_dir=config.run_generated_dir)
    if phase == "cleanup-plan":
        payload["cleanup_plan"] = cleanup_plan
        _emit(payload, as_json=args.print_json)
        return 0

    if phase == "cp5":
        try:
            cp5_payload = run_cp5_live_gate(
                config=config,
                corpus=corpus,
                query_matrix=query_matrix,
                validation_report=validation_report,
                execute_live=args.execute_live,
            )
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        _emit(cp5_payload, as_json=args.print_json)
        return 0 if cp5_payload.get("verdict") in {"pass", "degraded"} else 1

    if phase == "cp6":
        try:
            cp6_payload = run_cp6_live_execution(
                config=config,
                corpus=corpus,
                query_matrix=query_matrix,
                validation_report=validation_report,
                execute_live=args.execute_live,
            )
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        _emit(cp6_payload, as_json=args.print_json)
        return 0 if cp6_payload.get("verdict") in {"pass", "degraded"} else 1

    if phase == "cp7":
        try:
            cp7_payload = run_cp7_runtime_analysis(
                config=config,
                corpus=corpus,
                query_matrix=query_matrix,
                source_run_id=args.source_run_id or config.run_id,
            )
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        _emit(cp7_payload, as_json=args.print_json)
        return 0 if str(cp7_payload.get("verdict") or "").startswith("ready_for_cp8") else 1

    if phase == "cp8":
        try:
            cp8_payload = run_cp8_final_report(
                config=config,
                source_run_id=args.source_run_id or config.run_id,
            )
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        _emit(cp8_payload, as_json=args.print_json)
        return 0 if cp8_payload.get("verdict") != "blocked" else 1

    if phase == "all" and not args.dry_run:
        if not args.execute_live:
            print("Phase all requires --execute-live because it cleans, seeds, uploads, probes, and runs live queries.", file=sys.stderr)
            return 2
        cp5_payload = run_cp5_live_gate(
            config=config,
            corpus=corpus,
            query_matrix=query_matrix,
            validation_report=validation_report,
            execute_live=True,
        )
        if cp5_payload.get("verdict") not in {"pass", "degraded"}:
            _emit(cp5_payload, as_json=args.print_json)
            return 1
        cp6_payload = run_cp6_live_execution(
            config=config,
            corpus=corpus,
            query_matrix=query_matrix,
            validation_report=validation_report,
            execute_live=True,
        )
        payload["cp5"] = cp5_payload
        payload["cp6"] = cp6_payload
        payload["verdict"] = cp6_payload.get("verdict")
        _emit(payload if args.print_json else cp6_payload, as_json=args.print_json)
        return 0 if cp6_payload.get("verdict") in {"pass", "degraded"} else 1

    if phase not in {"fixtures", "all"}:
        print(f"Unsupported integration phase: {phase}", file=sys.stderr)
        return 2

    if args.dry_run:
        payload["dry_run"] = True
        payload["cleanup_plan"] = cleanup_plan
        if not args.print_json:
            _emit({"dry_run": True, "cleanup_plan": cleanup_plan}, as_json=False)

    fixture_result = generate_fixture_documents(
        corpus,
        run_id=config.run_id,
        output_dir=config.run_generated_dir,
        dry_run=args.dry_run,
    )
    payload["fixture_generation"] = fixture_result.to_dict()
    _emit(payload if args.print_json else {"fixture_generation": payload["fixture_generation"]}, as_json=args.print_json)
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the CE/MCP integration harness.")
    parser.add_argument(
        "--phase",
        choices=["all", "validate", "cleanup-plan", "fixtures", "cp5", "cp6", "cp7", "cp8"],
        default="all",
    )
    parser.add_argument("--validate-only", action="store_true", help="Validate manifests and exit without mutation.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned actions without writing generated fixtures.")
    parser.add_argument(
        "--execute-live",
        action="store_true",
        help="Required for CP5 live cleanup/seed/FP ingestion/vector probes.",
    )
    parser.add_argument("--run-id", type=_run_id_arg, help="Compact safe run id. Defaults to qaYYYYMMDDHHMMSS.")
    parser.add_argument("--corpus-manifest", help="Override corpus manifest path.")
    parser.add_argument("--query-matrix", help="Override query matrix path.")
    parser.add_argument("--generated-root", help="Override generated fixture root.")
    parser.add_argument("--source-run-id", type=_run_id_arg, help="For CP7/CP8, analyze artifacts from this source run id.")
    parser.add_argument("--print-json", action="store_true", help="Emit machine-readable JSON summaries.")
    return parser


def _print_validation(report) -> None:
    print("Validation:", "pass" if not report.errors else "fail")
    print("Counts:", json.dumps(report.counts, sort_keys=True))
    for issue in report.issues:
        print(f"{issue.severity.upper()}: {issue.path}: {issue.message}")


def _run_id_arg(value: str) -> str:
    try:
        return validate_run_id(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _emit(payload: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return
    if "cleanup_plan" in payload:
        plan = payload["cleanup_plan"]
        print(f"Non-mutating cleanup plan prepared for run_id={plan['run_id']}")
        print(f"Businesses: {', '.join(plan['business_ids'])}")
        print(f"Documents: {len(plan['document_ids'])}")
    if "fixture_generation" in payload:
        result = payload["fixture_generation"]
        mode = "planned" if result["dry_run"] else "generated"
        print(f"Fixtures {mode}: {result['document_count']} documents under {result['output_dir']}")
    if payload.get("phase") == "cp5":
        print(f"CP5 verdict: {payload.get('verdict')}")
        reports = payload.get("reports") or {}
        if reports:
            print(f"CP5 report: {reports.get('markdown')}")
    if payload.get("phase") == "cp6":
        print(f"CP6 verdict: {payload.get('verdict')}")
        print(f"CP6 verdict counts: {payload.get('verdict_counts')}")
        reports = payload.get("reports") or {}
        if reports:
            print(f"CP6 observations: {reports.get('observations_markdown')}")
            print(f"CP6 responses: {reports.get('responses_jsonl')}")
    if payload.get("phase") == "cp7":
        print(f"CP7 verdict: {payload.get('verdict')}")
        print(f"CP7 source run: {payload.get('source_run_id')}")
        reports = payload.get("reports") or {}
        if reports:
            print(f"CP7 report: {reports.get('markdown')}")
            print(f"CP7 findings: {reports.get('json')}")
    if payload.get("phase") == "cp8":
        print(f"CP8 verdict: {payload.get('verdict')}")
        print(f"CP8 source run: {payload.get('source_run_id')}")
        reports = payload.get("reports") or {}
        if reports:
            print(f"CP8 report: {reports.get('final_report')}")
            print(f"Yash review: {reports.get('human_review')}")


def _emit_json_if_requested(payload: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))


def _replace(config: IntegrationConfig, **changes: Any) -> IntegrationConfig:
    values = {
        "repo_root": config.repo_root,
        "run_id": config.run_id,
        "corpus_manifest_path": config.corpus_manifest_path,
        "query_matrix_path": config.query_matrix_path,
        "generated_root": config.generated_root,
        "reports_root": config.reports_root,
    }
    values.update(changes)
    return IntegrationConfig(**values)


if __name__ == "__main__":
    raise SystemExit(main())
