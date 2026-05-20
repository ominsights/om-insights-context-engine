"""Typed result models for the CE/MCP integration harness."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal


Severity = Literal["error", "warning", "info"]


@dataclass(frozen=True)
class ValidationIssue:
    severity: Severity
    path: str
    message: str


@dataclass
class ValidationReport:
    issues: list[ValidationIssue] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)

    def add(self, severity: Severity, path: str, message: str) -> None:
        self.issues.append(ValidationIssue(severity=severity, path=path, message=message))

    @property
    def errors(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "warning"]

    def extend(self, other: "ValidationReport") -> None:
        self.issues.extend(other.issues)
        self.counts.update(other.counts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": not self.errors,
            "counts": dict(self.counts),
            "issues": [issue.__dict__ for issue in self.issues],
        }


@dataclass(frozen=True)
class GeneratedDocument:
    document_id: str
    business_id: str
    filename: str
    output_path: Path
    sha256: str | None = None
    bytes_written: int = 0
    dry_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "business_id": self.business_id,
            "filename": self.filename,
            "output_path": str(self.output_path),
            "sha256": self.sha256,
            "bytes_written": self.bytes_written,
            "dry_run": self.dry_run,
        }


@dataclass(frozen=True)
class FixtureGenerationResult:
    run_id: str
    output_dir: Path
    documents: list[GeneratedDocument]
    dry_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "output_dir": str(self.output_dir),
            "dry_run": self.dry_run,
            "document_count": len(self.documents),
            "documents": [document.to_dict() for document in self.documents],
        }
