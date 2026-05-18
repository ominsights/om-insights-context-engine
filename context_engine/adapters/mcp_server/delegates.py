"""Shared base for MCP Server adapter responsibility delegates."""

from __future__ import annotations

from typing import Any


class ToolStageDelegate:
	"""Forward shared adapter state and peer delegate calls without mixin inheritance."""

	def __init__(self, adapter: Any) -> None:
		self._adapter = adapter

	def __getattr__(self, name: str) -> Any:
		adapter = object.__getattribute__(self, "_adapter")
		try:
			return getattr(adapter, name)
		except AttributeError:
			pass

		for peer_name in getattr(adapter, "_delegate_names", ()):
			peer = getattr(adapter, peer_name, None)
			if peer is None or peer is self:
				continue
			if hasattr(type(peer), name):
				return getattr(peer, name)

		raise AttributeError(f"{type(self).__name__!s} has no attribute {name!r}")
