"""Log offset capture and lightweight issue analysis for integration runs."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any

from tests.integration.runtime import LiveRuntimeConfig


LOG_FILES = {
    "context_engine": "context-engine.log",
    "mcp_server": "mcp-server.log",
    "file_processing": "file-processing.log",
    "business_service": "business-service.log",
}

ERROR_PATTERNS = (
    "traceback",
    "exception",
    "timed out",
)

DEGRADATION_PATTERNS = (
    "degraded",
    "falling through",
    "returned no results",
    "cache read failed",
)

_FAILED_NONZERO_PATTERN = re.compile(r"\bfailed\b(?![\"_:\s-]*0\b)")
_NO_STRUCTURED_LINE = object()


@dataclass(frozen=True)
class LogSnapshot:
    offsets: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {"offsets": dict(self.offsets)}


@dataclass
class LogIssue:
    service: str
    severity: str
    line: str

    def to_dict(self) -> dict[str, str]:
        return {"service": self.service, "severity": self.severity, "line": self.line}


@dataclass
class LogAnalysisResult:
    issues: list[LogIssue] = field(default_factory=list)
    scanned_bytes: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "issues": [issue.to_dict() for issue in self.issues],
            "scanned_bytes": dict(self.scanned_bytes),
        }


def capture_log_snapshot(runtime: LiveRuntimeConfig) -> LogSnapshot:
    offsets = {}
    for service, filename in LOG_FILES.items():
        path = runtime.logs_dir / filename
        offsets[service] = path.stat().st_size if path.exists() else 0
    return LogSnapshot(offsets=offsets)


def analyze_logs_since(runtime: LiveRuntimeConfig, snapshot: LogSnapshot, *, max_lines_per_service: int = 40) -> LogAnalysisResult:
    result = LogAnalysisResult()
    for service, filename in LOG_FILES.items():
        path = runtime.logs_dir / filename
        if not path.exists():
            continue
        start = snapshot.offsets.get(service, 0)
        with path.open("rb") as handle:
            handle.seek(start)
            raw = handle.read()
        result.scanned_bytes[service] = len(raw)
        text = raw.decode("utf-8", "replace")
        if start > 0 and text and not text.startswith("\n"):
            text = text.split("\n", 1)[1] if "\n" in text else ""
        service_issues = _issues_from_text(service, text)
        result.issues.extend(service_issues[:max_lines_per_service])
    return result


def _issues_from_text(service: str, text: str) -> list[LogIssue]:
    issues: list[LogIssue] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        structured_issue = _issue_from_structured_line(service, line)
        if structured_issue is not _NO_STRUCTURED_LINE:
            if structured_issue:
                issues.append(structured_issue)
            continue
        lower = f" {line.lower()}"
        if "deprecationwarning" in lower:
            issues.append(LogIssue(service=service, severity="notice", line=line[-1200:]))
        elif any(pattern in lower for pattern in ERROR_PATTERNS) or _FAILED_NONZERO_PATTERN.search(lower):
            issues.append(LogIssue(service=service, severity="error", line=line[-1200:]))
        elif " warning" in lower or any(pattern in lower for pattern in DEGRADATION_PATTERNS):
            issues.append(LogIssue(service=service, severity="warning", line=line[-1200:]))
    return issues


def _issue_from_structured_line(service: str, line: str) -> LogIssue | object | None:
    if not line.startswith("{"):
        return _NO_STRUCTURED_LINE
    try:
        payload = json.loads(line)
    except json.JSONDecodeError:
        return _NO_STRUCTURED_LINE
    if not isinstance(payload, dict):
        return _NO_STRUCTURED_LINE
    level = str(payload.get("level") or "").lower()
    if level in {"error", "critical", "fatal"}:
        return LogIssue(service=service, severity="error", line=line[-1200:])
    if level in {"warning", "warn"}:
        return LogIssue(service=service, severity="warning", line=line[-1200:])
    status = str(payload.get("status") or "").lower()
    if status in {"error", "failed", "failure", "timeout", "timed_out"}:
        return LogIssue(service=service, severity="error", line=line[-1200:])
    if _has_positive_failed_count(payload) or _has_degraded_true(payload):
        return LogIssue(service=service, severity="warning", line=line[-1200:])
    return None


def _has_positive_failed_count(value: Any) -> bool:
    if isinstance(value, dict):
        for key, item in value.items():
            if "failed" in str(key).lower():
                if isinstance(item, (int, float)) and item > 0:
                    return True
                if isinstance(item, str) and item.strip() not in {"", "0", "false", "False"}:
                    return True
            if _has_positive_failed_count(item):
                return True
    elif isinstance(value, list):
        return any(_has_positive_failed_count(item) for item in value)
    return False


def _has_degraded_true(value: Any) -> bool:
    if isinstance(value, dict):
        for key, item in value.items():
            if str(key).lower() == "degraded_mode" and item is True:
                return True
            if _has_degraded_true(item):
                return True
    elif isinstance(value, list):
        return any(_has_degraded_true(item) for item in value)
    return False
