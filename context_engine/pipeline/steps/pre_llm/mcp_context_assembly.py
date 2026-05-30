"""Pre-LLM MCP context assembly step."""

from typing import Any

from context_engine.fusion.protocols import MCPContextAssemblerProtocol
from context_engine.memory.context_loading.models import ParallelLoadResult
from context_engine.models.context_strategy import ContextStrategyTrace
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.protocols import PipelineStepProtocol, StepContract
from context_engine.scope import (
    SCOPE_MODE_CONTINUED,
    broad_document_search_allowed,
    document_count_for_scope,
    document_intent_without_scope,
    record_context_source_blocks,
    record_context_source_types,
    record_scope_identity,
    request_scope_mode,
    workspace_search_intent,
)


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
        if context.scope_decision:
            trace = context.scope_decision.to_trace() if hasattr(context.scope_decision, "to_trace") else {}
            mcp_context.memory["scope_decision"] = trace
            mcp_context.context_strategy.mark_actual(
                scope_decision=trace.get("decision"),
                scope_decision_source=(
                    (trace.get("frame") or {}).get("source")
                    if isinstance(trace.get("frame"), dict)
                    else None
                ),
                scope_decision_reason=trace.get("reason"),
                scope_decision_confidence=trace.get("confidence"),
                scope_age_turns=trace.get("scope_age_turns"),
                scope_ledger_size=trace.get("ledger_size"),
                scope_candidates=trace.get("candidates"),
            )
        if context.scope_ledger:
            mcp_context.memory["scope_ledger"] = (
                context.scope_ledger.to_meta()
                if hasattr(context.scope_ledger, "to_meta")
                else context.scope_ledger
            )
        scope_decision_kind = (
            getattr(context.scope_decision, "decision", None)
            if context.scope_decision
            else None
        )
        mode = (
            SCOPE_MODE_CONTINUED
            if scope_decision_kind in {"continued", "switch_back"}
            else request_scope_mode(request)
        )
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
            scope_mode=mode,
            scope_source=self._scope_source(mode, scope_decision_kind),
            document_count=document_count_for_scope(request, mcp_context),
            record_context_source_count=len(record_context_source_blocks(request)),
            record_context_source_types=record_context_source_types(request),
            document_intent_without_scope=document_intent_without_scope(request, mcp_context),
            workspace_search_intent=workspace_search_intent(request),
            broad_document_search_allowed=broad_document_search_allowed(request, mcp_context),
            **record_scope_identity(request),
        )
        if context.record_context_memory:
            mcp_context.memory["record_context_memory"] = dict(context.record_context_memory)
            mcp_context.context_strategy.mark_actual(
                record_context_hash=context.record_context_memory.get("record_context_hash"),
                record_context_version=context.record_context_memory.get("record_context_version"),
                record_context_source=context.record_context_memory.get("source"),
                record_context_memory_status=context.record_context_memory.get("status"),
                record_context_age_seconds=context.record_context_memory.get("record_context_age_seconds"),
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

    @staticmethod
    def _scope_source(mode: str, scope_decision_kind: str | None) -> str:
        """Name where this turn's evidence scope came from."""
        if scope_decision_kind in {"continued", "switch_back"}:
            return "scope_ledger"
        if mode == "workspace_search":
            return "workspace_search_intent"
        if mode == "record":
            return "record_scope"
        if mode == "document":
            return "document_selection"
        if mode == "empty_record":
            return "record_scope_empty"
        return "none"
