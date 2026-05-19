"""Pipeline contracts for in-process Context Engine request processing."""

from typing import Any, Optional, Protocol, runtime_checkable

from context_engine.pipeline.context import PipelineContext

__all__ = [
    "ContextEngineRequestProcessorProtocol",
    "PipelineRecipeProtocol",
    "PipelineStepProtocol",
]


@runtime_checkable
class ContextEngineRequestProcessorProtocol(Protocol):
    """Minimal request processor contract for cache interception and routers."""

    async def process_request(self, request: Any, trace_id: Optional[str] = None) -> Any:
        """Process a CE request and return an internal response bundle."""
        ...


@runtime_checkable
class PipelineRecipeProtocol(Protocol):
    """One route-level Context Engine use-case recipe."""

    name: str

    async def run(self, *, request: Any, tracker: Any) -> Any:
        """Run a named recipe for one request and return an internal response bundle."""
        ...


@runtime_checkable
class PipelineStepProtocol(Protocol):
    """One ordered capability step in an in-process CE pipeline."""

    name: str

    async def execute(self, context: PipelineContext) -> PipelineContext:
        """Read and update the per-request pipeline context."""
        ...

    def should_run(self, context: PipelineContext) -> bool:
        """Return False when this step is not needed for this request."""
        ...
