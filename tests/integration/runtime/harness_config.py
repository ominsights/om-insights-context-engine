"""Configuration helpers for the CE/MCP integration harness."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re


RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{1,39}$")


def default_run_id() -> str:
    """Return a compact run id that keeps CE request_id under 100 chars."""

    return "qa" + datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")


def validate_run_id(run_id: str) -> str:
    """Validate run ids before they become path or request-id material."""

    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError("run_id must be 2-40 chars and contain only letters, digits, '_' or '-'")
    return run_id


@dataclass(frozen=True)
class IntegrationConfig:
    repo_root: Path
    run_id: str
    corpus_manifest_path: Path
    query_matrix_path: Path
    generated_root: Path
    reports_root: Path

    @classmethod
    def from_defaults(cls, *, run_id: str | None = None) -> "IntegrationConfig":
        repo_root = Path(__file__).resolve().parents[3]
        integration_root = repo_root / "tests" / "integration"
        resolved_run_id = validate_run_id(run_id or default_run_id())
        return cls(
            repo_root=repo_root,
            run_id=resolved_run_id,
            corpus_manifest_path=integration_root / "manifests" / "corpus_manifest.json",
            query_matrix_path=integration_root / "manifests" / "query_matrix.json",
            generated_root=integration_root / "generated",
            reports_root=integration_root / "reports",
        )

    @property
    def workspace_root(self) -> Path:
        return self.repo_root.parent

    @property
    def integration_root(self) -> Path:
        return self.repo_root / "tests" / "integration"

    @property
    def run_generated_dir(self) -> Path:
        return self.generated_root / self.run_id

    @property
    def run_report_dir(self) -> Path:
        return self.reports_root / self.run_id
