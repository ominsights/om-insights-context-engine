"""Guardrails for the CE unit-test framework."""

from __future__ import annotations

import ast
import socket
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[3]


def _python_files(root: Path) -> list[Path]:
    return sorted(
        path for path in root.rglob("*.py") if "__pycache__" not in path.parts
    )


def test_ce_runtime_never_imports_mcp_server_package():
    offenders: list[str] = []
    for path in _python_files(REPO_ROOT / "context_engine"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
                "mcp_server"
            ):
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.module}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "mcp_server" or alias.name.startswith(
                        "mcp_server."
                    ):
                        offenders.append(f"{path.relative_to(REPO_ROOT)}:{alias.name}")

    assert offenders == []


def test_mcp_adapter_implementation_stays_in_adapter_package():
    adapter_root = REPO_ROOT / "context_engine" / "adapters" / "mcp_server"

    assert adapter_root.is_dir()
    assert (adapter_root / "discovery").is_dir()
    assert (adapter_root / "selection").is_dir()
    assert (adapter_root / "preparation").is_dir()
    assert (adapter_root / "materialization").is_dir()
    assert (adapter_root / "execution").is_dir()
    assert (adapter_root / "recovery").is_dir()
    assert (adapter_root / "postprocessing").is_dir()


def test_unit_gate_excludes_integration_tree():
    makefile = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")

    assert "test: test-unit" in makefile
    assert "$(PYTEST) tests/unit" in makefile
    assert "$(PYTEST) tests/integration" not in makefile


def test_unit_tests_block_live_network_sockets():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as raw_socket:
        with pytest.raises(
            AssertionError, match="Unit tests must not open live network sockets"
        ):
            raw_socket.connect(("127.0.0.1", 9))
