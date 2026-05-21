"""Pre-MCP validation for document and project evidence scope."""

from __future__ import annotations

from typing import Any

from context_engine.adapters.business_service.protocols import DocumentScopeValidationClientProtocol
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.protocols import PipelineStepProtocol, StepContract
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine.scope-validation")


class ScopeValidationStep(PipelineStepProtocol):
    """Remove unowned document/project scope before focus, tools, or evidence planning."""

    name = "scope_validation"
    contract = StepContract(
        name=name,
        requires=frozenset({"request", "tracker"}),
        provides=frozenset({"request", "scope_validation"}),
        stage_name="scope_validation",
    )

    def __init__(
        self,
        scope_validator: DocumentScopeValidationClientProtocol | None,
        *,
        enabled: bool = True,
        apply_filters: bool = True,
    ):
        self.scope_validator = scope_validator
        self.enabled = bool(enabled)
        self.apply_filters = bool(apply_filters)

    def should_run(self, context: PipelineContext) -> bool:
        if not self.enabled:
            return False
        filters = self._filters(context.request)
        return bool(
            self._filter_document_ids(filters)
            or filters.get("document_ids") == []
            or str(filters.get("project_id") or "").strip()
        )

    async def execute(self, context: PipelineContext) -> PipelineContext:
        filters = self._filters(context.request)
        explicit_empty_scope = filters.get("document_ids") == []
        requested_document_ids = self._filter_document_ids(filters)
        requested_project_id = str(filters.get("project_id") or "").strip() or None

        tracker = context.tracker
        tracker.start_stage("scope_validation")
        logger.info(
            "Document scope validation started",
            business_id=str(getattr(context.request, "business_id", "") or ""),
            requested_document_count=len(requested_document_ids),
            project_requested=bool(requested_project_id),
        )
        if explicit_empty_scope and not requested_project_id:
            context.scope_validation = {
                "status": "valid",
                "requested_document_count": 0,
                "owned_document_count": 0,
                "rejected_document_count": 0,
                "project_requested": False,
                "project_owned": None,
            }
            tracker.end_stage("scope_validation", metadata=context.scope_validation)
            logger.debug(
                "Document scope validation skipped for explicit empty document scope",
                business_id=str(getattr(context.request, "business_id", "") or ""),
            )
            return context

        if not self.scope_validator:
            logger.warning(
                "Document scope validation enabled but validator is unavailable",
                business_id=str(getattr(context.request, "business_id", "") or ""),
                requested_document_count=len(requested_document_ids),
                project_requested=bool(requested_project_id),
            )
            validation = self._unavailable_result(requested_document_ids, requested_project_id)
        else:
            validation = await self.scope_validator.validate_document_scope(
                business_id=str(getattr(context.request, "business_id", "") or ""),
                document_ids=requested_document_ids,
                project_id=requested_project_id,
            )

        owned_document_ids = self._owned_document_ids(validation)
        rejected_count = self._rejected_document_count(validation)
        project = validation.get("project") if isinstance(validation, dict) else {}
        project_owned = project.get("owned") if isinstance(project, dict) else None
        sanitized_filters = self._sanitized_filters(
            filters,
            owned_document_ids=owned_document_ids,
            project_owned=project_owned,
        )

        status = str(validation.get("status") or "unavailable") if isinstance(validation, dict) else "unavailable"
        context.scope_validation = {
            "status": status,
            "requested_document_count": len(requested_document_ids),
            "owned_document_count": len(owned_document_ids),
            "rejected_document_count": rejected_count,
            "project_requested": bool(requested_project_id),
            "project_owned": project_owned,
            "sanitized_filters": sanitized_filters,
        }
        if self.apply_filters:
            context.request = context.request.model_copy(update={"filters": sanitized_filters})
        tracker.end_stage("scope_validation", metadata=self._trace_metadata(context.scope_validation))

        if rejected_count or project_owned is False or status == "unavailable":
            tracker.add_warning(
                "INVALID_EVIDENCE_SCOPE" if status != "unavailable" else "EVIDENCE_SCOPE_VALIDATION_UNAVAILABLE",
                self._warning_message(status=status, rejected_count=rejected_count, project_owned=project_owned),
                "scope_validation",
                "warning",
            )
            logger.warning(
                "Document scope validation removed unverified scope",
                business_id=str(getattr(context.request, "business_id", "") or ""),
                status=status,
                requested_document_count=len(requested_document_ids),
                owned_document_count=len(owned_document_ids),
                rejected_document_count=rejected_count,
                project_owned=project_owned,
            )
        else:
            logger.info(
                "Document scope validation completed",
                business_id=str(getattr(context.request, "business_id", "") or ""),
                status=status,
                requested_document_count=len(requested_document_ids),
                owned_document_count=len(owned_document_ids),
                project_owned=project_owned,
            )

        return context


    @staticmethod
    def _filters(request: Any) -> dict[str, Any]:
        filters = getattr(request, "filters", None) or {}
        return dict(filters) if isinstance(filters, dict) else {}

    @staticmethod
    def _trace_metadata(scope_validation: dict[str, Any]) -> dict[str, Any]:
        """Return response-safe validation metadata without raw scope filters."""
        return {
            key: value
            for key, value in (scope_validation or {}).items()
            if key != "sanitized_filters"
        }

    @classmethod
    def _filter_document_ids(cls, filters: dict[str, Any]) -> list[str]:
        values: list[Any] = []
        if "document_id" in filters:
            values.append(filters.get("document_id"))
        if "document_ids" in filters and filters.get("document_ids") != []:
            raw = filters.get("document_ids")
            values.extend(raw if isinstance(raw, list) else [raw])
        return cls._normalize_ids(values)

    @classmethod
    def _sanitized_filters(
        cls,
        filters: dict[str, Any],
        *,
        owned_document_ids: list[str],
        project_owned: bool | None,
    ) -> dict[str, Any]:
        sanitized = dict(filters)
        owned = set(owned_document_ids)
        had_document_scope = "document_id" in sanitized or "document_ids" in sanitized
        had_project_scope = bool(str(sanitized.get("project_id") or "").strip())
        if "document_id" in sanitized:
            document_id = str(sanitized.get("document_id") or "").strip()
            if not document_id or document_id not in owned:
                sanitized.pop("document_id", None)
        if "document_ids" in sanitized and sanitized.get("document_ids") != []:
            filtered_ids = [document_id for document_id in cls._normalize_ids(sanitized.get("document_ids")) if document_id in owned]
            if filtered_ids:
                sanitized["document_ids"] = filtered_ids
            else:
                sanitized["document_ids"] = []
        elif had_document_scope and "document_id" not in sanitized and "document_ids" not in sanitized:
            sanitized["document_ids"] = []
        if sanitized.get("project_id") and project_owned is False:
            sanitized.pop("project_id", None)
            if not had_document_scope:
                sanitized["document_ids"] = []
        if had_project_scope and not sanitized.get("project_id") and not owned and not had_document_scope:
            sanitized["document_ids"] = []
        return sanitized

    @staticmethod
    def _owned_document_ids(validation: dict[str, Any]) -> list[str]:
        document_payload = validation.get("document_ids") if isinstance(validation, dict) else {}
        owned = document_payload.get("owned") if isinstance(document_payload, dict) else []
        return [str(document_id).strip() for document_id in owned or [] if str(document_id).strip()]

    @staticmethod
    def _rejected_document_count(validation: dict[str, Any]) -> int:
        document_payload = validation.get("document_ids") if isinstance(validation, dict) else {}
        rejected = document_payload.get("rejected") if isinstance(document_payload, dict) else []
        return len(rejected or [])

    @staticmethod
    def _warning_message(*, status: str, rejected_count: int, project_owned: bool | None) -> str:
        if status == "unavailable":
            return "Document scope could not be validated, so CE removed document/project scope before retrieval."
        if rejected_count and project_owned is False:
            return "CE removed document and project scope that is not owned by this business."
        if rejected_count:
            return "CE removed document scope that is not owned by this business."
        return "CE removed project scope that is not owned by this business."

    @classmethod
    def _unavailable_result(cls, document_ids: list[str], project_id: str | None) -> dict[str, Any]:
        return {
            "status": "unavailable",
            "document_ids": {
                "requested": list(document_ids),
                "owned": [],
                "rejected": [
                    {"document_id": document_id, "reason": "validation_unavailable"}
                    for document_id in document_ids
                ],
            },
            "project": {
                "requested": project_id,
                "owned": False if project_id else None,
                "document_ids": [],
            },
        }

    @staticmethod
    def _normalize_ids(values: Any) -> list[str]:
        if values is None:
            return []
        if isinstance(values, str):
            raw_values = [values]
        else:
            try:
                raw_values = list(values)
            except TypeError:
                raw_values = [values]
        normalized: list[str] = []
        seen: set[str] = set()
        for value in raw_values:
            text = str(value or "").strip()
            if not text or text in seen:
                continue
            seen.add(text)
            normalized.append(text)
        return normalized


class ScopeValidationApplyStep(PipelineStepProtocol):
    """Apply sanitized scope filters after parallel validation finishes."""

    name = "scope_validation_apply"
    contract = StepContract(
        name=name,
        requires=frozenset({"request", "scope_validation"}),
        provides=frozenset({"request"}),
        stage_name="scope_validation",
    )

    def __init__(self, *, enabled: bool = True):
        self.enabled = bool(enabled)

    def should_run(self, context: PipelineContext) -> bool:
        if not self.enabled:
            return False
        return isinstance(context.scope_validation, dict) and isinstance(
            context.scope_validation.get("sanitized_filters"), dict
        )

    async def execute(self, context: PipelineContext) -> PipelineContext:
        sanitized_filters = context.scope_validation.get("sanitized_filters")
        context.request = context.request.model_copy(update={"filters": dict(sanitized_filters or {})})
        return context
