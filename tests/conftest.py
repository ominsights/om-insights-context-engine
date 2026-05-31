"""Pytest guardrails for CE test ownership."""

from __future__ import annotations

import socket
from pathlib import Path
from typing import Any

import pytest


def _is_integration_path(path: Path, root: Path) -> bool:
    try:
        relative = path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return len(relative.parts) >= 2 and relative.parts[:2] == ("tests", "integration")


def pytest_collection_modifyitems(
    config: pytest.Config,
    items: list[pytest.Item],
) -> None:
    root = Path(str(config.rootpath))
    for item in items:
        path = Path(str(item.path))
        if _is_integration_path(path, root):
            item.add_marker(pytest.mark.integration)
            continue
        if item.get_closest_marker("integration") is None:
            item.add_marker(pytest.mark.unit)


@pytest.fixture(autouse=True)
def block_live_network_for_unit_tests(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    if request.node.get_closest_marker("integration") is not None:
        return

    def _blocked(*args: Any, **kwargs: Any) -> None:
        raise AssertionError(
            "Unit tests must not open live network sockets. "
            "Design live dependency coverage as an explicit integration suite."
        )

    monkeypatch.setattr(socket.socket, "connect", _blocked, raising=True)
    monkeypatch.setattr(socket.socket, "connect_ex", _blocked, raising=True)
    monkeypatch.setattr(socket, "create_connection", _blocked, raising=True)
