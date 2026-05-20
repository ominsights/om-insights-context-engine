"""Request-level safety guards for public Context Engine routes."""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException

from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine.security")


def require_concrete_user_identity(request: Any, *, route_name: str) -> None:
    """Reject pipeline requests that cannot be isolated to one concrete user."""

    missing = []
    if not str(getattr(request, "business_id", "") or "").strip():
        missing.append("business_id")
    if not str(getattr(request, "user_id", "") or "").strip():
        missing.append("user_id")
    if not missing:
        return

    request_id = getattr(request, "request_id", None)
    logger.warning(
        "Context Engine request rejected because tenant/user identity was incomplete",
        event="ce_identity_rejected",
        route_name=route_name,
        request_id=request_id,
        missing_fields=missing,
    )
    raise HTTPException(
        status_code=400,
        detail={
            "code": "CE_IDENTITY_REQUIRED",
            "message": "Context Engine requires concrete business_id and user_id for pipeline requests.",
            "missing_fields": missing,
            "route": route_name,
            "request_id": request_id,
        },
    )
