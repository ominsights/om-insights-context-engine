"""Pre-LLM MCP context assembly step."""

from typing import Any

from context_engine.fusion.protocols import MCPContextAssemblerProtocol
from context_engine.memory.context_loading.models import ParallelLoadResult
from context_engine.models.context_strategy import ContextStrategyTrace
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.protocols import PipelineStepProtocol, StepContract


class MCPContextAssemblyStep(PipelineStepProtocol):
    """Assemble MCPContext and attach response-safe strategy tracing."""

    name = "mcp_context_assembly"
    contract = StepContract(
        name=name,
        requires=frozenset({"request", "tracker"}),
        provides=frozenset({"mcp_context"}),
        stage_name="context_assembly",
    )

    def __init__(self, mcp_assembler: MCPContextAssemblerProtocol):
        self.mcp_assembler = mcp_assembler

    def should_run(self, context: PipelineContext) -> bool:
        return True

    async def execute(self, context: PipelineContext) -> PipelineContext:
        request = context.request
        context_needs = context.context_needs
        mcp_context = self.mcp_assembler.assemble(
            request,
            context.langchain_memory,
            context.business_resources
            or self._business_resources_from_direct_fields(context),
            context.tracker,
        )
        mcp_context.context_strategy = ContextStrategyTrace.from_plan(context_needs)
        if context.recipe_name:
            mcp_context.context_strategy.recipe_name = context.recipe_name
        if context.active_focus:
            mcp_context.memory["active_focus"] = context.active_focus.model_dump()
            mcp_context.context_strategy.set_active_focus(context.active_focus)
        mcp_context.context_strategy.mark_actual(
            cross_session_loaded=bool(
                mcp_context.memory.get("previous_session_context")
            ),
            kb_entries_loaded=self._count_kb_entries(
                getattr(mcp_context, "kb_context", None)
            ),
            idempotency_key_present=bool(
                getattr(request, "idempotency_key", None)
                or (getattr(request, "metadata", None) or {}).get("idempotency_key")
            ),
        )
        if context.scope_validation:
            mcp_context.context_strategy.mark_actual(
                scope_validation_status=context.scope_validation.get("status"),
                scope_rejected_document_count=context.scope_validation.get(
                    "rejected_document_count"
                ),
                scope_project_owned=context.scope_validation.get("project_owned"),
            )

        if context_needs and getattr(context_needs, "refinement_applied", False):
            mcp_context.memory["query_rewrite"] = (
                f"Original query: {getattr(context_needs, 'original_query', context.original_query)}\n"
                f"Effective query: {getattr(context_needs, 'effective_query', request.query)}\n"
                f"Intent: {getattr(context_needs, 'refinement_intent', context_needs.query_type)}"
            )

        context.mcp_context = mcp_context
        return context

    @staticmethod
    def _business_resources_from_direct_fields(
        context: PipelineContext,
    ) -> ParallelLoadResult:
        """Build the legacy aggregate resource shape for recipes that load only selected blocks."""
        return ParallelLoadResult(
            cross_session_memory=context.cross_session_context or {},
            kb_entries=list(context.kb_entries or []),
            load_times=dict(context.context_load_times or {}),
            errors=list(context.context_load_errors or []),
        )

    @staticmethod
    def _count_kb_entries(kb_context: Any) -> int:
        """Count resolved KB entries without exposing their content."""
        if not kb_context:
            return 0
        if getattr(kb_context, "trace", None):
            return len(kb_context.trace or [])
        total = 0
        for field in (
            "policies",
            "style_guides",
            "checklists",
            "terminologies",
            "templates",
            "exemplars",
        ):
            total += len(getattr(kb_context, field, None) or [])
        return total
