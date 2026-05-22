"""Deterministic legal fixture generation for the CP4 harness."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from tests.integration.contracts.models import FixtureGenerationResult, GeneratedDocument


def generate_fixture_documents(
    corpus: dict[str, Any],
    *,
    run_id: str,
    output_dir: Path,
    dry_run: bool = False,
) -> FixtureGenerationResult:
    businesses = {business["business_id"]: business for business in corpus.get("businesses", [])}
    projects = {project["project_id"]: project for project in corpus.get("projects", [])}
    generated: list[GeneratedDocument] = []

    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)

    for document in corpus.get("documents", []):
        business = businesses.get(document.get("business_id"), {})
        project = projects.get(document.get("project_id"), {})
        filename = str(document["filename"])
        output_path = _safe_output_path(output_dir, str(document["business_id"]), str(document["document_id"]), filename)
        if dry_run:
            generated.append(
                GeneratedDocument(
                    document_id=document["document_id"],
                    business_id=document["business_id"],
                    filename=filename,
                    output_path=output_path,
                    dry_run=True,
                )
            )
            continue

        output_path.parent.mkdir(parents=True, exist_ok=True)
        pages = _document_pages(document, business=business, project=project)
        pdf_bytes = _build_pdf(pages)
        output_path.write_bytes(pdf_bytes)
        generated.append(
            GeneratedDocument(
                document_id=document["document_id"],
                business_id=document["business_id"],
                filename=filename,
                output_path=output_path,
                sha256=hashlib.sha256(pdf_bytes).hexdigest(),
                bytes_written=len(pdf_bytes),
            )
        )

    result = FixtureGenerationResult(run_id=run_id, output_dir=output_dir, documents=generated, dry_run=dry_run)
    if not dry_run:
        manifest_path = output_dir / "artifacts_manifest.json"
        manifest_path.write_text(json.dumps(result.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    return result


def _document_pages(document: dict[str, Any], *, business: dict[str, Any], project: dict[str, Any]) -> list[list[str]]:
    page_count = max(1, int(document.get("pages") or 1))
    pages: list[list[str]] = [[] for _ in range(page_count)]

    pages[0].extend(
        [
            "OMINSIGHTS CE/MCP INTEGRATION FIXTURE",
            f"Document ID: {document['document_id']}",
            f"Business ID: {document['business_id']}",
            f"Business Name: {business.get('display_name', '')}",
            f"Project ID: {document['project_id']}",
            f"Project Name: {project.get('name', '')}",
            f"Filename: {document['filename']}",
            f"Document Type: {document['document_type']}",
            f"Jurisdiction: {document.get('jurisdiction', '')}",
            f"Matter: {document.get('matter', '')}",
            "",
            "This document is a deterministic QA fixture for retrieval, evidence planning, and tenant isolation tests.",
            "",
            "Known Phrases",
        ]
    )

    for index, phrase in enumerate(document.get("known_phrases", []), start=1):
        target_page = min(index, page_count) - 1
        pages[target_page].append(f"Known Phrase {index}: {phrase}")

    ground_truth = document.get("ground_truth") or {}
    truth_lines = ["", "Ground Truth Facts"]
    for key in sorted(ground_truth):
        truth_lines.append(f"{key}: {ground_truth[key]}")
    pages[-1].extend(truth_lines)

    if document.get("contamination_trap_for"):
        pages[-1].append(f"Contamination Trap For: {document['contamination_trap_for']}")

    for page_number, lines in enumerate(pages, start=1):
        lines.insert(0, f"Page {page_number} of {page_count}")
        while len(lines) < 8:
            lines.append(f"Fixture filler line {len(lines)} for {document['document_id']}.")
    return pages


def _safe_output_path(output_dir: Path, business_id: str, document_id: str, filename: str) -> Path:
    if "/" in business_id or "\\" in business_id or ".." in business_id:
        raise ValueError(f"Unsafe business_id for fixture path: {business_id}")
    if "/" in document_id or "\\" in document_id or ".." in document_id:
        raise ValueError(f"Unsafe document_id for fixture path: {document_id}")
    if Path(filename).name != filename or "/" in filename or "\\" in filename or ".." in filename:
        raise ValueError(f"Unsafe filename for fixture path: {filename}")
    root = output_dir.resolve()
    candidate = (root / business_id / document_id / filename).resolve()
    if root not in candidate.parents:
        raise ValueError(f"Fixture path escaped output root: {candidate}")
    return candidate


def _build_pdf(pages: list[list[str]]) -> bytes:
    objects: list[bytes | None] = []

    def add(obj: bytes | None) -> int:
        objects.append(obj)
        return len(objects)

    catalog_id = add(None)
    pages_id = add(None)
    font_id = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    page_ids: list[int] = []

    for page_lines in pages:
        content = _page_content_stream(page_lines)
        content_id = add(b"<< /Length " + str(len(content)).encode("ascii") + b" >>\nstream\n" + content + b"\nendstream")
        page_id = add(
            (
                f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>"
            ).encode("ascii")
        )
        page_ids.append(page_id)

    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")
    kids = " ".join(f"{page_id} 0 R" for page_id in page_ids)
    objects[pages_id - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")

    pdf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for object_id, obj in enumerate(objects, start=1):
        if obj is None:
            raise RuntimeError(f"PDF object {object_id} was not populated")
        offsets.append(len(pdf))
        pdf.extend(f"{object_id} 0 obj\n".encode("ascii"))
        pdf.extend(obj)
        pdf.extend(b"\nendobj\n")

    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(pdf)


def _page_content_stream(lines: list[str]) -> bytes:
    commands = ["BT", "/F1 9 Tf", "50 750 Td"]
    for index, line in enumerate(lines[:48]):
        if index:
            commands.append("0 -14 Td")
        commands.append(f"({_escape_pdf_text(line)}) Tj")
    commands.append("ET")
    return "\n".join(commands).encode("ascii")


def _escape_pdf_text(value: str) -> str:
    return (
        value.encode("ascii", "replace")
        .decode("ascii")
        .replace("\\", "\\\\")
        .replace("(", "\\(")
        .replace(")", "\\)")
        .replace("\r", " ")
        .replace("\n", " ")
    )
