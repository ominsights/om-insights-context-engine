"""Composable parallel step group for Python pipeline recipes."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Sequence
from typing import Any

from context_engine.models.execution_warning import (
    WARN_PIPELINE_STEP_FAILED,
    WARN_PIPELINE_STEP_TIMEOUT,
)
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.protocols import PipelineStepProtocol, StepContract


class ParallelStepGroup(PipelineStepProtocol):
    """Run independent pipeline steps concurrently while behaving like one step."""

    def __init__(
        self,
        *,
        name: str,
        steps: Sequence[PipelineStepProtocol],
        stage_name: str | None = None,
        metadata_builder: Callable[[PipelineContext], dict[str, Any]] | None = None,
        requires: set[str] | frozenset[str] | None = None,
        provides: set[str] | frozenset[str] | None = None,
    ):
        self.name = name
        self.steps = tuple(steps)
        self.stage_name = stage_name
        self.metadata_builder = metadata_builder
        self.contract = self._build_contract(requires=requires, provides=provides)

    def should_run(self, context: PipelineContext) -> bool:
        return any(step.should_run(context) for step in self.steps)

    async def execute(self, context: PipelineContext) -> PipelineContext:
        enabled_steps = [step for step in self.steps if step.should_run(context)]
        if not enabled_steps:
            return context

        if self.stage_name:
            context.tracker.start_stage(self.stage_name)
        results = await asyncio.gather(
            *(self._execute_child(step, context) for step in enabled_steps),
            return_exceptions=True,
        )
        errors = [result for result in results if isinstance(result, Exception)]
        if errors:
            if self.stage_name:
                metadata = self._build_metadata(context)
                metadata["error"] = str(errors[0])
                context.tracker.end_stage(
                    self.stage_name, status="failed", metadata=metadata
                )
            raise errors[0]
        if self.stage_name:
            context.tracker.end_stage(
                self.stage_name, metadata=self._build_metadata(context)
            )
        return context

    def _build_metadata(self, context: PipelineContext) -> dict[str, Any]:
        if not self.metadata_builder:
            return {}
        return dict(self.metadata_builder(context) or {})

    def _build_contract(
        self,
        *,
        requires: set[str] | frozenset[str] | None,
        provides: set[str] | frozenset[str] | None,
    ) -> StepContract:
        child_contracts = [
            contract
            for step in self.steps
            if isinstance((contract := getattr(step, "contract", None)), StepContract)
        ]
        return StepContract(
            name=self.name,
            requires=frozenset(requires)
            if requires is not None
            else frozenset().union(
                *(contract.requires for contract in child_contracts)
            ),
            provides=frozenset(provides)
            if provides is not None
            else frozenset().union(
                *(contract.provides for contract in child_contracts)
            ),
            stage_name=self.stage_name,
        )

    async def _execute_child(
        self, step: PipelineStepProtocol, context: PipelineContext
    ) -> PipelineContext:
        contract = self._contract_for(step)
        start = time.perf_counter()
        try:
            if contract.timeout_ms and contract.timeout_ms > 0:
                return await asyncio.wait_for(
                    step.execute(context), timeout=contract.timeout_ms / 1000
                )
            return await step.execute(context)
        except asyncio.TimeoutError:
            if contract.failure_policy == "fail_request":
                raise
            self._warn_child_failure(
                context,
                contract,
                code=WARN_PIPELINE_STEP_TIMEOUT,
                message_suffix=f"timed out after {contract.timeout_ms}ms",
            )
            return context
        except Exception as exc:
            if contract.failure_policy == "fail_request":
                raise
            self._warn_child_failure(
                context,
                contract,
                code=WARN_PIPELINE_STEP_FAILED,
                message_suffix=f"failed and was skipped: {exc}",
            )
            return context
        finally:
            self._record_child_latency(context, step.name, time.perf_counter() - start)

    @staticmethod
    def _contract_for(step: PipelineStepProtocol) -> StepContract:
        contract = getattr(step, "contract", None)
        if isinstance(contract, StepContract):
            return contract
        return StepContract(name=getattr(step, "name", step.__class__.__name__))

    @staticmethod
    def _record_child_latency(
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
    def _warn_child_failure(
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
