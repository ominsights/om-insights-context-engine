"""Pipeline contracts for in-process Context Engine request processing."""

from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Protocol, runtime_checkable

from context_engine.pipeline.context import PipelineContext

FailurePolicy = Literal["fail_request", "degrade", "warn_continue"]

__all__ = [
    "ContextEngineRequestProcessorProtocol",
    "FailurePolicy",
    "PipelineContractError",
    "PipelineRecipeProtocol",
    "StepContract",
    "PipelineStepProtocol",
]


class PipelineContractError(ValueError):
    """Raised when a recipe composes steps in an invalid order."""


@dataclass(frozen=True)
class StepContract:
    """Static contract used to validate and observe recipe composition."""

    name: str
    requires: frozenset[str] = field(default_factory=frozenset)
    provides: frozenset[str] = field(default_factory=frozenset)
    failure_policy: FailurePolicy = "fail_request"
    timeout_ms: Optional[int] = None
    stage_name: Optional[str] = None

    def with_name(self, name: str) -> "StepContract":
        """Return this contract with a route/profile-specific step name."""
        return StepContract(
            name=name,
            requires=self.requires,
            provides=self.provides,
            failure_policy=self.failure_policy,
            timeout_ms=self.timeout_ms,
            stage_name=self.stage_name,
        )


@runtime_checkable
class ContextEngineRequestProcessorProtocol(Protocol):
    """Minimal request processor contract for cache interception and routers."""

    async def process_request(
        self, request: Any, trace_id: Optional[str] = None
    ) -> Any:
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
    contract: StepContract

    async def execute(self, context: PipelineContext) -> PipelineContext:
        """Read and update the per-request pipeline context."""
        ...

    def should_run(self, context: PipelineContext) -> bool:
        """Return False when this step is not needed for this request."""
        ...
