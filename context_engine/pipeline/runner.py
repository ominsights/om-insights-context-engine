"""Simple in-process runner for Python-composed Context Engine pipelines."""

import asyncio
import time
from collections.abc import Sequence

from context_engine.models.execution_warning import (
    WARN_PIPELINE_STEP_FAILED,
    WARN_PIPELINE_STEP_TIMEOUT,
)
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.protocols import (
    PipelineContractError,
    PipelineStepProtocol,
    StepContract,
)

PIPELINE_INITIAL_FIELDS = frozenset({"request", "tracker"})


class PipelineRunner:
    """Execute an ordered list of validated pipeline steps."""

    def __init__(
        self,
        *,
        name: str,
        steps: Sequence[PipelineStepProtocol],
        initial_fields: frozenset[str] | None = None,
        validate_contracts: bool = True,
    ):
        self.name = name
        self.steps = tuple(steps)
        self.initial_fields = frozenset(initial_fields or PIPELINE_INITIAL_FIELDS)
        self.contract = self._build_contract(validate_contracts=validate_contracts)

    async def run(self, context: PipelineContext) -> PipelineContext:
        """Run enabled steps in order and return the final context."""
        for step in self.steps:
            if step.should_run(context):
                context = await self._execute_step(step, context)
        return context

    async def _execute_step(
        self, step: PipelineStepProtocol, context: PipelineContext
    ) -> PipelineContext:
        contract = self._contract_for(step)
        start = time.perf_counter()
        try:
            if contract.timeout_ms and contract.timeout_ms > 0:
                result = await asyncio.wait_for(
                    step.execute(context), timeout=contract.timeout_ms / 1000
                )
            else:
                result = await step.execute(context)
        except asyncio.TimeoutError:
            if contract.failure_policy == "fail_request":
                raise
            self._warn_step_failure(
                context,
                contract,
                code=WARN_PIPELINE_STEP_TIMEOUT,
                message_suffix=f"timed out after {contract.timeout_ms}ms",
            )
            return context
        except Exception as exc:
            if contract.failure_policy == "fail_request":
                raise
            self._warn_step_failure(
                context,
                contract,
                code=WARN_PIPELINE_STEP_FAILED,
                message_suffix=f"failed and was skipped: {exc}",
            )
            return context
        finally:
            self._record_step_latency(context, step.name, time.perf_counter() - start)
        return result

    def _build_contract(self, *, validate_contracts: bool) -> StepContract:
        available = set(self.initial_fields)
        provided = set()
        for step in self.steps:
            contract = self._contract_for(step)
            missing = sorted(contract.requires - available)
            if missing and validate_contracts:
                raise PipelineContractError(
                    f"Pipeline '{self.name}' step '{step.name}' requires missing field(s): {', '.join(missing)}"
                )
            available.update(contract.provides)
            provided.update(contract.provides)
        return StepContract(
            name=self.name, requires=self.initial_fields, provides=frozenset(provided)
        )

    @staticmethod
    def _contract_for(step: PipelineStepProtocol) -> StepContract:
        contract = getattr(step, "contract", None)
        if isinstance(contract, StepContract):
            return contract
        return StepContract(name=getattr(step, "name", step.__class__.__name__))

    @staticmethod
    def _record_step_latency(
        context: PipelineContext, step_name: str, duration_seconds: float
    ) -> None:
        latency_ms = round(duration_seconds * 1000, 2)
        tracker = getattr(context, "tracker", None)
        tracker_context = getattr(tracker, "context", None)
        metrics = getattr(tracker_context, "metrics", None)
        if isinstance(metrics, dict):
            metrics.setdefault("pipeline_step_latency_ms", {})[step_name] = latency_ms
            return
        if hasattr(tracker, "record_metric"):
            tracker.record_metric(f"pipeline_step.{step_name}.latency_ms", latency_ms)

    @staticmethod
    def _warn_step_failure(
        context: PipelineContext,
        contract: StepContract,
        *,
        code: str,
        message_suffix: str,
    ) -> None:
        tracker = getattr(context, "tracker", None)
        if hasattr(tracker, "add_warning"):
            tracker.add_warning(
                code,
                f"Pipeline step '{contract.name}' {message_suffix}",
                contract.stage_name or contract.name,
                "degraded" if contract.failure_policy == "degrade" else "warning",
            )
