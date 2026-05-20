"""Business Service adapter for document-scope validation."""

from __future__ import annotations

from typing import Any

import httpx

from context_engine.adapters.business_service.protocols import DocumentScopeValidationClientProtocol
from context_engine.adapters.business_service.transport import BusinessServiceTransport
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine.document-scope")

_DEFAULT_BUSINESS_SERVICE_URL = "http://localhost:8005"


class BusinessServiceDocumentScopeClient(DocumentScopeValidationClientProtocol):
    """Validate document/project scope before CE can plan MCP evidence."""

    def __init__(
        self,
        business_service_url: str = _DEFAULT_BUSINESS_SERVICE_URL,
        internal_service_api_key: str = "",
        timeout: float = 2.0,
    ) -> None:
        self.transport = BusinessServiceTransport(
            base_url=business_service_url or _DEFAULT_BUSINESS_SERVICE_URL,
            internal_service_api_key=internal_service_api_key,
            default_timeout=timeout,
        )
        self.timeout = float(timeout or 2.0)

    async def validate_document_scope(
        self,
        *,
        business_id: str,
        document_ids: list[str],
        project_id: str | None = None,
    ) -> dict[str, Any]:
        """Return a normalized validation result, failing closed on transport errors."""
        clean_document_ids = self._normalize_ids(document_ids)
        clean_project_id = str(project_id or "").strip() or None
        if not business_id or (not clean_document_ids and not clean_project_id):
            return self._empty_result(status="no_scope")

        path = f"/v1/business/{business_id}/document-scope/validate"
        try:
            response = await self.transport.post_json(
                path,
                payload={"document_ids": clean_document_ids, "project_id": clean_project_id},
                timeout=self.timeout,
            )
            if response.status_code != 200:
                logger.warning(
                    "Document scope validation returned non-200",
                    business_id=business_id,
                    status_code=response.status_code,
                    requested_document_count=len(clean_document_ids),
                    project_requested=bool(clean_project_id),
                )
                return self._unavailable_result(clean_document_ids, clean_project_id)
            payload = response.json()
            data = payload.get("data") if isinstance(payload, dict) else None
            return data if isinstance(data, dict) else self._unavailable_result(clean_document_ids, clean_project_id)
        except (httpx.TimeoutException, httpx.ConnectError) as exc:
            logger.warning(
                "Document scope validation unavailable",
                business_id=business_id,
                error_type=exc.__class__.__name__,
                requested_document_count=len(clean_document_ids),
                project_requested=bool(clean_project_id),
            )
            return self._unavailable_result(clean_document_ids, clean_project_id)
        except Exception as exc:
            logger.warning(
                "Document scope validation failed",
                business_id=business_id,
                error_type=exc.__class__.__name__,
                requested_document_count=len(clean_document_ids),
                project_requested=bool(clean_project_id),
            )
            return self._unavailable_result(clean_document_ids, clean_project_id)

    @classmethod
    def _unavailable_result(cls, document_ids: list[str], project_id: str | None) -> dict[str, Any]:
        return {
            **cls._empty_result(status="unavailable"),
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
    def _empty_result(*, status: str) -> dict[str, Any]:
        return {
            "status": status,
            "document_ids": {"requested": [], "owned": [], "rejected": []},
            "project": {"requested": None, "owned": None, "document_ids": []},
        }

    @staticmethod
    def _normalize_ids(values: list[str] | None) -> list[str]:
        seen: set[str] = set()
        normalized: list[str] = []
        for value in values or []:
            text = str(value or "").strip()
            if not text or text in seen:
                continue
            seen.add(text)
            normalized.append(text)
        return normalized
