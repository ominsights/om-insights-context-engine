"""Observability contracts.

Used by: ContextEnginePipelineOrchestrator
Implemented by: TelemetryCoordinator
Wired in: CoreInfraContainer
"""

from typing import Any, Optional, Protocol, runtime_checkable

__all__ = ["TelemetryProtocol"]


@runtime_checkable
class TelemetryProtocol(Protocol):
	"""Telemetry and observability."""

	def track_request(self, request: Any, trace_id: Optional[str] = None) -> Any:
		"""Track request lifecycle."""
		...
