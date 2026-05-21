"""Business Service adapter for observe-only learning observations."""

from __future__ import annotations

from typing import Any, Dict

from context_engine.adapters.business_service.protocols import LearningObservationClientProtocol
from context_engine.adapters.business_service.transport import BusinessServiceTransport
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine.learning")

_DEFAULT_BUSINESS_SERVICE_URL = "http://localhost:8005"


class BusinessServiceLearningObservationClient(LearningObservationClientProtocol):
    """Send post-turn learning observations to the Business Service owner."""

    def __init__(
        self,
        business_service_url: str = _DEFAULT_BUSINESS_SERVICE_URL,
        internal_service_api_key: str = "",
        timeout: float = 3.0,
    ) -> None:
        self.transport = BusinessServiceTransport(
            base_url=business_service_url or _DEFAULT_BUSINESS_SERVICE_URL,
            internal_service_api_key=internal_service_api_key,
            default_timeout=timeout,
        )
        self.timeout = max(0.1, float(timeout or 3.0))

    async def record_learning_observations(
        self,
        *,
        business_id: str,
        payload: Dict[str, Any],
        timeout: float | None = None,
    ) -> None:
        """Record observe-only candidates and swallow transport failures."""
        if not business_id or not payload:
            return
        try:
            response = await self.transport.post_json(
                f"/v1/business/{business_id}/learning-observations",
                payload=payload,
                timeout=timeout or self.timeout,
            )
            if response.status_code != 200:
                logger.warning(
                    "Learning observation ingest returned non-200",
                    business_id=business_id,
                    status_code=response.status_code,
                    candidate_count=len(payload.get("candidates") or []),
                )
        except Exception as exc:
            logger.warning(
                "Learning observation ingest failed open",
                business_id=business_id,
                error_type=exc.__class__.__name__,
                candidate_count=len(payload.get("candidates") or []),
            )
