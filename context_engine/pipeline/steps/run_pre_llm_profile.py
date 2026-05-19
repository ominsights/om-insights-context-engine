"""Pipeline step that runs a named Pre-LLM profile runner."""

from dataclasses import dataclass, field
from typing import Any

from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.protocols import PipelineStepProtocol
from context_engine.pipeline.runner import PipelineRunner


@dataclass(frozen=True)
class PreLLMProfileOutputContract:
    """Runtime fields a recipe requires from its Pre-LLM profile."""

    required_context_fields: frozenset[str] = field(default_factory=frozenset)
    required_result_fields: frozenset[str] = field(default_factory=frozenset)
    non_empty_context_fields: frozenset[str] = field(default_factory=frozenset)
    non_empty_result_fields: frozenset[str] = field(default_factory=frozenset)


class RunPreLLMProfileStep(PipelineStepProtocol):
    """Run a recipe-owned Pre-LLM profile and require its result envelope."""

    def __init__(
        self,
        runner: PipelineRunner,
        *,
        name: str,
        output_contract: PreLLMProfileOutputContract | None = None,
    ):
        self.runner = runner
        self.name = name
        self.contract = runner.contract.with_name(name)
        self.output_contract = output_contract or PreLLMProfileOutputContract()

    def should_run(self, context: PipelineContext) -> bool:
        return context.response_bundle is None

    async def execute(self, context: PipelineContext) -> PipelineContext:
        context = await self.runner.run(context)
        if context.pre_llm_result is None:
            raise RuntimeError(
                f"Pre-LLM profile '{self.runner.name}' completed without pre_llm_result"
            )
        self._mark_recipe_name(context)
        self._validate_output_contract(context)
        return context

    @staticmethod
    def _mark_recipe_name(context: PipelineContext) -> None:
        recipe_name = getattr(context, "recipe_name", None)
        if not recipe_name:
            return
        for strategy in (
            getattr(getattr(context, "mcp_context", None), "context_strategy", None),
            getattr(
                getattr(getattr(context, "pre_llm_result", None), "mcp_context", None),
                "context_strategy",
                None,
            ),
        ):
            if strategy is not None and hasattr(strategy, "recipe_name"):
                strategy.recipe_name = recipe_name

    def _validate_output_contract(self, context: PipelineContext) -> None:
        result = context.pre_llm_result
        contract = self.output_contract
        missing_context = self._missing_fields(
            context, contract.required_context_fields
        )
        missing_result = self._missing_fields(result, contract.required_result_fields)
        empty_context = self._empty_fields(context, contract.non_empty_context_fields)
        empty_result = self._empty_fields(result, contract.non_empty_result_fields)

        if not (missing_context or missing_result or empty_context or empty_result):
            return

        details = []
        if missing_context:
            details.append(f"missing context field(s): {', '.join(missing_context)}")
        if missing_result:
            details.append(
                f"missing pre_llm_result field(s): {', '.join(missing_result)}"
            )
        if empty_context:
            details.append(f"empty context field(s): {', '.join(empty_context)}")
        if empty_result:
            details.append(f"empty pre_llm_result field(s): {', '.join(empty_result)}")
        raise RuntimeError(
            f"Pre-LLM profile '{self.runner.name}' did not satisfy output contract: "
            + "; ".join(details)
        )

    @staticmethod
    def _missing_fields(target: Any, fields: frozenset[str]) -> list[str]:
        return sorted(
            field_name
            for field_name in fields
            if getattr(target, field_name, None) is None
        )

    @staticmethod
    def _empty_fields(target: Any, fields: frozenset[str]) -> list[str]:
        empty = []
        for field_name in fields:
            value = getattr(target, field_name, None)
            if value is None:
                continue
            try:
                is_empty = hasattr(value, "__len__") and len(value) == 0
            except TypeError:
                is_empty = False
            if is_empty:
                empty.append(field_name)
        return sorted(empty)
