"""Fixture ingestion through the live File Processing service."""

from __future__ import annotations

from dataclasses import dataclass
import shutil
import time
from typing import Any

import httpx

from tests.integration.contracts.models import FixtureGenerationResult
from tests.integration.runtime.environment import LiveRuntimeConfig


@dataclass(frozen=True)
class RawUpload:
    document_id: str
    business_id: str
    filename: str
    source_path: str
    storage_key: str
    bytes_written: int

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass(frozen=True)
class FPIngestionResult:
    document_id: str
    business_id: str
    status: str
    chunks_count: int
    duration_ms: int
    response: dict[str, Any]
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "business_id": self.business_id,
            "status": self.status,
            "chunks_count": self.chunks_count,
            "duration_ms": self.duration_ms,
            "response": self.response,
            "error": self.error,
        }


def prepare_local_raw_uploads(fixtures: FixtureGenerationResult, runtime: LiveRuntimeConfig) -> list[RawUpload]:
    uploads: list[RawUpload] = []
    for document in fixtures.documents:
        storage_key = f"documents/{document.business_id}/{document.document_id}.pdf"
        destination = runtime.local_upload_dir / storage_key
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(document.output_path, destination)
        uploads.append(
            RawUpload(
                document_id=document.document_id,
                business_id=document.business_id,
                filename=document.filename,
                source_path=str(document.output_path),
                storage_key=storage_key,
                bytes_written=destination.stat().st_size,
            )
        )
    return uploads


def process_documents_via_fp(
    *,
    corpus: dict[str, Any],
    query_matrix: dict[str, Any],
    uploads: list[RawUpload],
    runtime: LiveRuntimeConfig,
    timeout_seconds: float = 240.0,
) -> list[FPIngestionResult]:
    docs_by_id = {doc["document_id"]: doc for doc in corpus.get("documents") or []}
    user_ids = ((query_matrix.get("defaults") or {}).get("user_ids_by_business") or {})
    results: list[FPIngestionResult] = []
    with httpx.Client(base_url=runtime.fp_url, timeout=timeout_seconds) as client:
        for upload in uploads:
            fixture = docs_by_id[upload.document_id]
            payload = {
                "document_id": upload.document_id,
                "user_id": user_ids.get(upload.business_id, "qa-user"),
                "business_id": upload.business_id,
                "filename": upload.filename,
                "mime_type": "application/pdf",
                "s3_bucket": "local",
                "s3_key": upload.storage_key,
                "file_size": upload.bytes_written,
                "vertical": "legal",
                "metadata": {
                    "suite_id": corpus.get("suite_id"),
                    "document_type": fixture.get("document_type"),
                    "project_id": fixture.get("project_id"),
                    "jurisdiction": fixture.get("jurisdiction"),
                    "matter": fixture.get("matter"),
                    "source": "ce_mcp_integration_fixture",
                },
                "processing_mode": "default",
                "action": "parse",
            }
            started = time.perf_counter()
            try:
                response = client.post("/process", json=payload)
                duration_ms = int((time.perf_counter() - started) * 1000)
                response.raise_for_status()
                body = response.json()
                error = None
            except Exception as exc:
                duration_ms = int((time.perf_counter() - started) * 1000)
                body = {}
                error = str(exc)
            results.append(
                FPIngestionResult(
                    document_id=upload.document_id,
                    business_id=upload.business_id,
                    status=str(body.get("status") or ""),
                    chunks_count=int(body.get("chunks_count") or 0),
                    duration_ms=duration_ms,
                    response=body,
                    error=error,
                )
            )
    return results
