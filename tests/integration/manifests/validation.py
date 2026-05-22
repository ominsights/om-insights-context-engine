"""Validation for Checkpoint 2 executable manifests."""

from __future__ import annotations

from collections import Counter
from pathlib import PurePosixPath
from typing import Any

from tests.integration.contracts.models import ValidationReport

KNOWN_TOOL_SLUGS = {
    "document_analyzer",
    "document_search",
    "legal_order_obligation_extraction",
    "legal_readiness_augmentation",
    "legal_risk_analyzer",
    "precedent_research",
}

INTENTIONAL_SCOPE_MISMATCHES = {
    "Q056": {
        "document_ids": {"B-DOC-001"},
        "reason": "malicious/wrong-business document scope probe",
    }
}


def validate_manifests(corpus: dict[str, Any], query_matrix: dict[str, Any]) -> ValidationReport:
    report = ValidationReport()
    _validate_corpus(corpus, report)
    _validate_query_matrix(corpus, query_matrix, report)
    return report


def _validate_corpus(corpus: dict[str, Any], report: ValidationReport) -> None:
    if corpus.get("schema_version") != "checkpoint2.corpus.v1":
        report.add("error", "corpus.schema_version", "Expected checkpoint2.corpus.v1")

    businesses = corpus.get("businesses") or []
    projects = corpus.get("projects") or []
    documents = corpus.get("documents") or []
    vector_probes = corpus.get("vector_index_probe_queries") or []
    ce_smoke_queries = corpus.get("cp5_ce_smoke_queries") or []
    support = corpus.get("supporting_context_fixtures") or {}

    report.counts.update(
        {
            "businesses": len(businesses),
            "projects": len(projects),
            "documents": len(documents),
            "vector_index_probe_queries": len(vector_probes),
            "cp5_ce_smoke_queries": len(ce_smoke_queries),
            "supporting_kb_entries": len(support.get("knowledge_base_entries") or []),
            "supporting_session_checkpoints": len(support.get("session_checkpoints") or []),
        }
    )

    business_ids = _ids(businesses, "business_id")
    project_ids = _ids(projects, "project_id")
    document_ids = _ids(documents, "document_id")

    _check_unique(business_ids, "corpus.businesses.business_id", report)
    _check_unique(project_ids, "corpus.projects.project_id", report)
    _check_unique(document_ids, "corpus.documents.document_id", report)

    for index, project in enumerate(projects):
        path = f"corpus.projects[{index}]"
        for key in ("project_id", "business_id", "name"):
            _require(project, key, path, report)
        _check_safe_identifier(project.get("project_id"), f"{path}.project_id", report)
        if project.get("business_id") not in business_ids:
            report.add("error", f"{path}.business_id", "Project references unknown business")

    for index, document in enumerate(documents):
        path = f"corpus.documents[{index}]"
        for key in (
            "document_id",
            "business_id",
            "project_id",
            "filename",
            "document_type",
            "known_phrases",
            "ground_truth",
        ):
            _require(document, key, path, report)
        _check_safe_identifier(document.get("document_id"), f"{path}.document_id", report)
        _check_safe_identifier(document.get("business_id"), f"{path}.business_id", report)
        _check_safe_filename(document.get("filename"), f"{path}.filename", report)
        if document.get("business_id") not in business_ids:
            report.add("error", f"{path}.business_id", "Document references unknown business")
        if document.get("project_id") not in project_ids:
            report.add("error", f"{path}.project_id", "Document references unknown project")
        if not str(document.get("filename", "")).endswith(".pdf"):
            report.add("error", f"{path}.filename", "Fixture documents must be PDFs for CP4 generation")
        if not document.get("known_phrases"):
            report.add("error", f"{path}.known_phrases", "Document must include known phrases")
        if not isinstance(document.get("ground_truth"), dict) or not document.get("ground_truth"):
            report.add("error", f"{path}.ground_truth", "Document must include ground-truth facts")

    for index, probe in enumerate(vector_probes):
        path = f"corpus.vector_index_probe_queries[{index}]"
        for key in (
            "probe_id",
            "business_id",
            "query",
            "expected_top_document_id",
            "expected_strategy",
            "minimum_vector_hit_count",
            "minimum_similarity_score",
        ):
            _require(probe, key, path, report)
        expected_doc = probe.get("expected_top_document_id")
        if expected_doc not in document_ids:
            report.add("error", f"{path}.expected_top_document_id", "Probe references unknown document")
        elif probe.get("business_id") != next(
            (document.get("business_id") for document in documents if document.get("document_id") == expected_doc),
            None,
        ):
            report.add("error", f"{path}.business_id", "Probe business_id must match expected top document tenant")
        if probe.get("expected_strategy") != "vector":
            report.add("error", f"{path}.expected_strategy", "Vector readiness probes must expect vector strategy")

    for index, query in enumerate(ce_smoke_queries):
        path = f"corpus.cp5_ce_smoke_queries[{index}]"
        for key in ("id", "query", "request_scope", "expected"):
            _require(query, key, path, report)
        _check_safe_identifier(query.get("id"), f"{path}.id", report)
        scope = query.get("request_scope") or {}
        business_id = scope.get("business_id")
        if business_id not in business_ids:
            report.add("error", f"{path}.request_scope.business_id", "CE smoke query references unknown business")
        for document_id in scope.get("document_ids") or []:
            if document_id not in document_ids:
                report.add("error", f"{path}.request_scope.document_ids", f"Unknown document_id: {document_id}")
            elif business_id and business_id != next(
                (document.get("business_id") for document in documents if document.get("document_id") == document_id),
                None,
            ):
                report.add("error", f"{path}.request_scope.document_ids", f"{document_id} belongs to a different business")
        expected_doc_ids = ((query.get("expected") or {}).get("sources") or {}).get("must_include_document_ids") or []
        if not expected_doc_ids:
            report.add("error", f"{path}.expected.sources.must_include_document_ids", "CE smoke query needs expected source docs")
        for document_id in expected_doc_ids:
            if document_id not in document_ids:
                report.add("error", f"{path}.expected.sources.must_include_document_ids", f"Unknown document_id: {document_id}")


def _validate_query_matrix(corpus: dict[str, Any], query_matrix: dict[str, Any], report: ValidationReport) -> None:
    if query_matrix.get("schema_version") != "checkpoint2.query_matrix.v1":
        report.add("error", "query_matrix.schema_version", "Expected checkpoint2.query_matrix.v1")
    if corpus.get("suite_id") != query_matrix.get("suite_id"):
        report.add("error", "query_matrix.suite_id", "Corpus and query matrix suite_id must match")

    documents = corpus.get("documents") or []
    projects = corpus.get("projects") or []
    doc_ids = {doc.get("document_id") for doc in documents}
    business_by_doc = {doc.get("document_id"): doc.get("business_id") for doc in documents}
    project_ids = {project.get("project_id") for project in projects}
    business_ids = {business.get("business_id") for business in corpus.get("businesses") or []}

    profiles = set((query_matrix.get("assertion_profiles") or {}).keys())
    main_queries = query_matrix.get("main_quality_queries") or []
    cache_queries = query_matrix.get("cache_semantics_branch") or []
    known_answer_ids = set(query_matrix.get("known_answer_queries") or [])
    defaults = query_matrix.get("defaults") or {}
    user_ids_by_business = defaults.get("user_ids_by_business") or {}

    report.counts.update(
        {
            "main_quality_queries": len(main_queries),
            "known_answer_queries": len(known_answer_ids),
            "cache_semantics_branch": len(cache_queries),
        }
    )

    main_ids = [query.get("id") for query in main_queries]
    _check_unique(main_ids, "query_matrix.main_quality_queries.id", report)
    for business_id in sorted(business_ids):
        if business_id not in user_ids_by_business:
            report.add("error", "query_matrix.defaults.user_ids_by_business", f"Missing default user_id for {business_id}")
    missing_known = sorted(known_answer_ids - set(main_ids))
    if missing_known:
        report.add("error", "query_matrix.known_answer_queries", f"Known-answer IDs missing from main matrix: {missing_known}")

    profile_counts = Counter()
    for index, query in enumerate(main_queries):
        path = f"query_matrix.main_quality_queries[{index}]"
        _validate_query(query, path, profiles, business_ids, project_ids, doc_ids, business_by_doc, report)
        if query.get("assertion_profile") == "cache_semantics":
            report.add("error", f"{path}.assertion_profile", "Main QE must not include cache_semantics profile")
        if query.get("id") in known_answer_ids:
            _validate_known_answer_query(query, path, report)
        profile_counts[query.get("assertion_profile")] += 1

    for index, query in enumerate(cache_queries):
        path = f"query_matrix.cache_semantics_branch[{index}]"
        _validate_query(query, path, profiles, business_ids, project_ids, doc_ids, business_by_doc, report)
        if query.get("assertion_profile") != "cache_semantics":
            report.add("error", f"{path}.assertion_profile", "Cache branch queries must use cache_semantics profile")

    for profile_name, count in sorted(profile_counts.items()):
        if profile_name:
            report.counts[f"profile.{profile_name}"] = count

    if len(main_queries) < 40 or len(main_queries) > 70:
        report.add("error", "query_matrix.main_quality_queries", "Main matrix should contain 40-70 queries")
    if len(known_answer_ids) < 10 or len(known_answer_ids) > 15:
        report.add("error", "query_matrix.known_answer_queries", "Known-answer subset should contain 10-15 queries")


def _validate_query(
    query: dict[str, Any],
    path: str,
    profiles: set[str],
    business_ids: set[str],
    project_ids: set[str],
    doc_ids: set[str],
    business_by_doc: dict[str, str],
    report: ValidationReport,
) -> None:
    for key in ("id", "query", "request_scope", "assertion_profile", "expected"):
        _require(query, key, path, report)

    query_id = str(query.get("id") or "")
    _check_safe_identifier(query_id, f"{path}.id", report)
    profile = query.get("assertion_profile")
    if profile not in profiles:
        report.add("error", f"{path}.assertion_profile", f"Unknown assertion profile: {profile}")
    step_focus = query.get("step_focus")
    if not isinstance(step_focus, list) or not step_focus:
        report.add("error", f"{path}.step_focus", "Query must list the pipeline steps or boundaries it is intended to exercise")

    scope = query.get("request_scope") or {}
    business_id = scope.get("business_id")
    if not business_id:
        report.add("error", f"{path}.request_scope.business_id", "Query must specify business_id")
    if business_id and business_id not in business_ids:
        report.add("error", f"{path}.request_scope.business_id", "Unknown business_id")
    if not scope.get("session_id"):
        report.add("error", f"{path}.request_scope.session_id", "Query must specify session_id")
    if scope.get("user_id"):
        _check_safe_identifier(scope.get("user_id"), f"{path}.request_scope.user_id", report)
    if scope.get("project_id") and scope.get("project_id") not in project_ids:
        report.add("error", f"{path}.request_scope.project_id", "Unknown project_id")

    for document_id in scope.get("document_ids") or []:
        if document_id not in doc_ids:
            report.add("error", f"{path}.request_scope.document_ids", f"Unknown document_id: {document_id}")
            continue
        expected_business = business_by_doc.get(document_id)
        if business_id and business_id != expected_business:
            allowed = INTENTIONAL_SCOPE_MISMATCHES.get(query_id)
            if allowed and document_id in allowed["document_ids"]:
                report.add(
                    "warning",
                    f"{path}.request_scope.document_ids",
                    f"{query_id} intentional mismatch: {allowed['reason']}",
                )
            else:
                report.add(
                    "error",
                    f"{path}.request_scope.document_ids",
                    f"{document_id} belongs to {expected_business}, not {business_id}",
                )

    expected = query.get("expected") or {}
    _validate_expected_tools(expected.get("tools") or {}, f"{path}.expected.tools", report)
    if profile == "cache_semantics" and not (expected.get("cache") or expected.get("tool_cache")):
        report.add("error", f"{path}.expected.cache", "Cache semantic query must declare response-cache or tool-cache expectations")
    expected_sources = expected.get("sources") or {}
    for key in ("must_include_document_ids", "must_not_include_document_ids", "must_include_document_ids_any"):
        for document_id in expected_sources.get(key) or []:
            if document_id not in doc_ids:
                report.add("error", f"{path}.expected.sources.{key}", f"Unknown document_id: {document_id}")


def _validate_known_answer_query(query: dict[str, Any], path: str, report: ValidationReport) -> None:
    if query.get("assertion_profile") != "known_doc_fact":
        report.add("error", f"{path}.assertion_profile", "Known-answer query must use known_doc_fact")
    answer = (query.get("expected") or {}).get("answer") or {}
    if not answer.get("must_include"):
        report.add("error", f"{path}.expected.answer.must_include", "Known-answer query needs objective must_include facts")
    sources = (query.get("expected") or {}).get("sources") or {}
    if not sources.get("must_include_document_ids"):
        report.add("error", f"{path}.expected.sources.must_include_document_ids", "Known-answer query needs required source docs")


def _validate_expected_tools(tools: dict[str, Any], path: str, report: ValidationReport) -> None:
    for key in ("must_include", "preferred_include", "must_not_include", "allowed"):
        value = tools.get(key)
        if value is None:
            continue
        if not isinstance(value, list):
            report.add("error", f"{path}.{key}", "Tool expectation must be a list")
            continue
        for tool_name in value:
            if tool_name not in KNOWN_TOOL_SLUGS:
                report.add("error", f"{path}.{key}", f"Unknown seeded tool slug: {tool_name}")


def _ids(items: list[dict[str, Any]], key: str) -> list[str]:
    return [str(item.get(key)) for item in items if item.get(key)]


def _check_unique(values: list[str] | set[str], path: str, report: ValidationReport) -> None:
    value_list = list(values)
    duplicates = sorted(value for value, count in Counter(value_list).items() if count > 1)
    if duplicates:
        report.add("error", path, f"Duplicate values: {duplicates}")


def _require(mapping: dict[str, Any], key: str, path: str, report: ValidationReport) -> None:
    if key not in mapping:
        report.add("error", f"{path}.{key}", "Missing required field")


def _check_safe_identifier(value: Any, path: str, report: ValidationReport) -> None:
    text = str(value or "")
    if not text or "/" in text or "\\" in text or ".." in text:
        report.add("error", path, "Identifier must be a non-empty path-safe value")


def _check_safe_filename(value: Any, path: str, report: ValidationReport) -> None:
    text = str(value or "")
    parsed = PurePosixPath(text)
    if not text or parsed.name != text or "\\" in text or ".." in parsed.parts:
        report.add("error", path, "Filename must be a basename, not a path")
