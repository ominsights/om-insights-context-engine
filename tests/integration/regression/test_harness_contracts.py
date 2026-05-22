import json
from pathlib import Path

from tests.integration.live.ce_mcp_smoke import build_ce_smoke_request
from tests.integration.runtime.harness_config import IntegrationConfig
from tests.integration.gates.cp7_runtime_analysis import run_cp7_runtime_analysis
from tests.integration.gates.cp8_final_report import run_cp8_final_report
from tests.integration.fixture_generation.pdf_documents import generate_fixture_documents
from tests.integration.analysis.logs import _issues_from_text
from tests.integration.manifests.io import load_json_file
from tests.integration.reporting.writers import write_cp5_report
from tests.integration.run import main
from tests.integration.runtime.environment import LiveRuntimeConfig
from tests.integration.contracts.cleanup_plan import build_scoped_cleanup_plan
from tests.integration.manifests.validation import validate_manifests


def test_current_manifests_validate_with_only_intentional_scope_warning():
    config = IntegrationConfig.from_defaults(run_id="qa-test")
    corpus = load_json_file(config.corpus_manifest_path)
    query_matrix = load_json_file(config.query_matrix_path)

    report = validate_manifests(corpus, query_matrix)

    assert report.errors == []
    assert len(report.warnings) == 1
    assert "Q056" in report.warnings[0].message
    assert report.counts["documents"] == 16
    assert report.counts["main_quality_queries"] == 64
    assert report.counts["known_answer_queries"] == 15
    assert report.counts["cache_semantics_branch"] == 14
    assert report.counts["vector_index_probe_queries"] == 7
    assert report.counts["cp5_ce_smoke_queries"] == 3


def test_fixture_generation_dry_run_does_not_write(tmp_path: Path):
    config = IntegrationConfig.from_defaults(run_id="qa-test")
    corpus = load_json_file(config.corpus_manifest_path)

    result = generate_fixture_documents(corpus, run_id="qa-test", output_dir=tmp_path / "generated", dry_run=True)

    assert result.dry_run is True
    assert len(result.documents) == 16
    assert not (tmp_path / "generated").exists()


def test_fixture_generation_writes_valid_pdf_artifacts(tmp_path: Path):
    config = IntegrationConfig.from_defaults(run_id="qa-test")
    corpus = load_json_file(config.corpus_manifest_path)

    result = generate_fixture_documents(corpus, run_id="qa-test", output_dir=tmp_path / "generated")

    assert len(result.documents) == 16
    first = result.documents[0]
    assert first.output_path.exists()
    assert first.output_path.read_bytes().startswith(b"%PDF-1.4")
    assert (tmp_path / "generated" / "artifacts_manifest.json").exists()


def test_fixture_generation_handles_duplicate_filenames_in_same_business(tmp_path: Path):
    config = IntegrationConfig.from_defaults(run_id="qa-test")
    corpus = load_json_file(config.corpus_manifest_path)

    result = generate_fixture_documents(corpus, run_id="qa-test", output_dir=tmp_path / "generated")
    duplicate_name_docs = [
        document for document in result.documents if document.filename == "vendor-agreement-cloud-ops-zenith-infosystems.pdf"
    ]

    assert len(duplicate_name_docs) == 3
    assert len({document.output_path for document in duplicate_name_docs}) == 3
    assert all(document.output_path.exists() for document in duplicate_name_docs)


def test_fixture_generation_rejects_path_escape(tmp_path: Path):
    corpus = {
        "businesses": [{"business_id": "qa-lawfirm-a"}],
        "projects": [{"project_id": "qa-project"}],
        "documents": [
            {
                "document_id": "A-DOC-001",
                "business_id": "qa-lawfirm-a",
                "project_id": "qa-project",
                "filename": "../escape.pdf",
                "document_type": "bad_fixture",
                "pages": 1,
                "known_phrases": ["unsafe"],
                "ground_truth": {"fact": "unsafe"},
            }
        ],
    }

    try:
        generate_fixture_documents(corpus, run_id="qa-test", output_dir=tmp_path / "generated")
    except ValueError as exc:
        assert "Unsafe filename" in str(exc)
    else:
        raise AssertionError("Expected unsafe filename to be rejected")


def test_cli_validate_only_passes():
    assert main(["--validate-only", "--run-id", "qa-test"]) == 0


def test_cli_print_json_is_single_parseable_object(capsys):
    assert main(["--validate-only", "--run-id", "qa-test", "--print-json"]) == 0
    output = capsys.readouterr().out
    payload = json.loads(output)
    assert payload["validation"]["ok"] is True
    assert payload["validation"]["counts"]["documents"] == 16


def test_cli_rejects_unsafe_run_id():
    try:
        main(["--validate-only", "--run-id", "../bad"])
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("Expected invalid run_id to be rejected")


def test_cleanup_plan_is_non_mutating_and_preserves_tool_catalog():
    config = IntegrationConfig.from_defaults(run_id="qa-test")
    corpus = load_json_file(config.corpus_manifest_path)

    plan = build_scoped_cleanup_plan(corpus, run_id="qa-test", generated_dir=config.run_generated_dir)

    assert plan["mcp_server"]["tools"] == "do_not_delete"
    assert plan["storage_keys"][0].startswith("documents/qa-lawfirm-a/")
    assert plan["files"]["raw_storage_keys"] == plan["storage_keys"]
    assert all("business_id" in clause for clause in plan["business_service"]["documents"]["$or"])
    assert all("business_id" in clause for clause in plan["business_service"]["knowledge_base_entries"]["$or"])


def test_cp5_phase_requires_explicit_live_flag():
    assert main(["--phase", "cp5", "--run-id", "qa-test"]) == 2


def test_runtime_public_dict_redacts_secret_values(monkeypatch):
    monkeypatch.setenv("CE_API_KEY", "secret-ce-key")
    monkeypatch.setenv("OPENAI_API_KEY", "secret-openai-key")
    config = IntegrationConfig.from_defaults(run_id="qa-test")

    public = LiveRuntimeConfig.from_environment(config).public_dict()
    rendered = json.dumps(public)

    assert public["ce_api_key_configured"] is True
    assert public["openai_api_key_configured"] is True
    assert "secret-ce-key" not in rendered
    assert "secret-openai-key" not in rendered


def test_cp5_report_writer_creates_json_and_markdown(tmp_path: Path):
    paths = write_cp5_report(
        tmp_path,
        {
            "run_id": "qa-test",
            "phase": "cp5",
            "verdict": "fail",
            "validation": {"ok": True},
            "health": [{"name": "health.context_engine", "status": "fail", "error": "offline"}],
            "fp_ingestion": [],
            "document_readiness": [],
            "known_phrase_probes": [],
            "tenant_chunk_integrity": {"name": "tenant_chunk_integrity.qa_scope", "status": "pass"},
            "vector_probes": [],
            "ce_smoke_probes": [],
            "log_analysis": {"issues": []},
        },
    )

    assert Path(paths["json"]).exists()
    assert Path(paths["markdown"]).exists()
    assert "CP5 Live Setup Gate" in Path(paths["markdown"]).read_text(encoding="utf-8")


def test_ce_smoke_request_forces_document_search_and_bypasses_cache():
    config = IntegrationConfig.from_defaults(run_id="qa-test")
    query_matrix = load_json_file(config.query_matrix_path)
    query = next(item for item in query_matrix["main_quality_queries"] if item["id"] == "Q001")

    request = build_ce_smoke_request(query=query, query_matrix=query_matrix, run_id="qa-test")

    assert request["active_tools"] == ["document_search"]
    assert request["filters"]["document_ids"] == ["A-DOC-003"]
    assert request["business_id"] == "qa-lawfirm-a"
    assert request["user_id"] == "qa-user-partner-a"
    assert request["metadata"]["execution_policy"]["skip_cache"] is True
    assert request["metadata"]["execution_policy"]["cache_write"] is False


def test_log_analysis_ignores_info_fields_that_contain_failed_or_timeout_words():
    text = "\n".join(
        [
            '{"level":"INFO","message":"Stage: llm_invocation - complete","llm_timeout_seconds":45.0}',
            '{"level":"INFO","message":"Persistence outcome recorded","post_turn_hooks_failed":0,"degraded_mode":false}',
            '{"level":"INFO","message":"Persistence outcome recorded","post_turn_hooks_failed":1}',
            "module.py:1: LangChainDeprecationWarning: deprecated",
        ]
    )

    issues = _issues_from_text("context_engine", text)

    assert [issue.severity for issue in issues] == ["warning", "notice"]


def test_cp7_runtime_analysis_counts_only_real_provider_429s(tmp_path: Path):
    source_dir = tmp_path / "reports" / "qa-cp6-source"
    source_dir.mkdir(parents=True)
    q001_log = source_dir / "Q001.log"
    q036_log = source_dir / "Q036.log"
    q001_log.write_text('{"query_hash":"hash-with-429-but-not-rate-limit"}\n', encoding="utf-8")
    q036_log.write_text(
        "\n".join(
            [
                '{"query_hash":"another-429-looking-hash"}',
                'HTTP Request: POST https://api.openai.com/v1/chat/completions "HTTP/1.1 429 Too Many Requests"',
            ]
        ),
        encoding="utf-8",
    )
    records = [
        _cp7_record("Q001", "PASS", q001_log),
        _cp7_record(
            "Q036",
            "FAIL",
            q036_log,
            log_issues=[
                {
                    "category": "tool_execution",
                    "line": "Tool execution timed out for precedent_research after 18.0s",
                    "service": "context_engine",
                    "severity": "error",
                }
            ],
        ),
    ]
    (source_dir / "responses.jsonl").write_text(
        "\n".join(json.dumps(record) for record in records),
        encoding="utf-8",
    )

    config = IntegrationConfig(
        repo_root=tmp_path,
        run_id="qa-cp7-out",
        corpus_manifest_path=tmp_path / "corpus.json",
        query_matrix_path=tmp_path / "queries.json",
        generated_root=tmp_path / "generated",
        reports_root=tmp_path / "reports",
    )
    payload = run_cp7_runtime_analysis(
        config=config,
        corpus={"businesses": [{"business_id": "qa-lawfirm-a", "documents": [{"document_id": "A-DOC-001"}]}]},
        query_matrix={
            "main_quality_queries": [
                {
                    "id": "Q001",
                    "request_scope": {"business_id": "qa-lawfirm-a"},
                    "expected": {"sources": {"citations_required": True}},
                },
                {
                    "id": "Q036",
                    "request_scope": {"business_id": "qa-lawfirm-a"},
                    "expected": {},
                },
            ],
            "cache_semantics_branch": [],
        },
        source_run_id="qa-cp6-source",
    )

    findings = json.loads(Path(payload["reports"]["json"]).read_text(encoding="utf-8"))

    assert findings["metrics"]["provider_429_retry_count"] == 1
    assert findings["metrics"]["query_windows_with_429"] == 1
    assert findings["pipeline_findings"]["mcp_tool_selection_execution"]["query_ids"] == ["Q036"]
    assert findings["cp8_readiness"]["p1_followup_query_ids"] == ["Q036"]


def test_cp8_final_report_writes_human_review_file(tmp_path: Path):
    source_dir = tmp_path / "reports" / "qa-cp7-source"
    source_dir.mkdir(parents=True)
    (source_dir / "cp7_runtime_findings.json").write_text(
        json.dumps(
            {
                "source_run_id": "qa-cp6-source",
                "metrics": {
                    "total_queries": 2,
                    "verdict_counts": {"PASS": 1, "FAIL": 1},
                    "known_answer_pass": 1,
                    "known_answer_total": 1,
                    "tool_selection_clean": 1,
                    "tool_selection_total": 2,
                    "citation_source_clean": 1,
                    "citation_source_required": 2,
                    "evidence_scope_clean": 2,
                    "evidence_scope_total": 2,
                    "tenant_isolation_pass": 1,
                    "tenant_isolation_total": 1,
                    "response_cache_exact_hits": 1,
                    "response_cache_semantic_hits": 0,
                    "latency_p95_ms": 1000,
                    "latency_max_ms": 1200,
                    "provider_429_retry_count": 0,
                    "query_windows_with_429": 0,
                },
                "contamination_checks": {"verdict": "pass", "wrong_business_source_or_plan_ids": []},
                "cp8_readiness": {
                    "hard_blockers": [],
                    "p1_followup_query_ids": ["Q036"],
                    "ready_for_cp8": True,
                },
            }
        ),
        encoding="utf-8",
    )
    config = IntegrationConfig(
        repo_root=tmp_path,
        run_id="qa-cp8-out",
        corpus_manifest_path=tmp_path / "corpus.json",
        query_matrix_path=tmp_path / "queries.json",
        generated_root=tmp_path / "generated",
        reports_root=tmp_path / "reports",
    )

    payload = run_cp8_final_report(config=config, source_run_id="qa-cp7-source")

    report = Path(payload["reports"]["final_report"])
    human = Path(payload["reports"]["human_review"])
    assert report.exists()
    assert human.exists()
    assert "court-prep trustworthy" in human.read_text(encoding="utf-8")
    assert payload["verdict"] == "ready_for_cp8_with_p1_followups"


def _cp7_record(query_id: str, verdict: str, log_path: Path, *, log_issues=None) -> dict:
    return {
        "query_id": query_id,
        "branch": "main",
        "assertion_profile": "known_doc_fact",
        "http_status_code": 200,
        "query_log_path": str(log_path),
        "timing": {"duration_ms": 1000},
        "verdict": verdict,
        "response_analysis": {
            "cache": {"hit": False, "tier": None},
            "checks": [],
            "context_strategy": {
                "actual": {
                    "blocked_tools": [],
                    "cross_session_loaded": False,
                    "evidence_plan": {"nodes": [], "status": "not_applicable"},
                },
                "recipe_name": "conversational_query",
            },
            "evidence_status": "not_applicable",
            "execution_warnings": [],
            "recipe_name": "conversational_query",
            "source_document_ids": ["A-DOC-001"],
            "evidence_plan_document_ids": ["A-DOC-001"],
        },
        "log_analysis": {
            "cached_tool_line_count": 0,
            "checks": [],
            "issues": log_issues or [],
            "matched_line_count": 1,
        },
    }
