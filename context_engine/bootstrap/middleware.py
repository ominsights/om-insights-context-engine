"""FastAPI middleware registration for Context Engine."""

import os
import uuid

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from context_engine.config.cors import (
    ALLOW_CREDENTIALS,
    ALLOWED_HEADERS,
    ALLOWED_METHODS,
    ALLOWED_ORIGINS,
    EXPOSE_HEADERS,
    MAX_AGE_SECONDS,
)
from context_engine.security.admission_control import (
    AdmissionRejected,
    admission_controller,
)
from shared_layer.logging import DevLoggingMiddleware, LoggingMiddleware
from shared_layer.utils import is_local_environment


def register_middlewares(app: FastAPI) -> None:
    """Attach edge middleware in the same order as the previous app module."""
    app.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_credentials=ALLOW_CREDENTIALS,
        allow_methods=ALLOWED_METHODS,
        allow_headers=ALLOWED_HEADERS,
        expose_headers=EXPOSE_HEADERS,
        max_age=MAX_AGE_SECONDS,
    )
    _register_trace_id_middleware(app)
    app.add_middleware(LoggingMiddleware, service="context-engine")

    if is_local_environment(os.getenv("ENVIRONMENT", "local")):
        app.add_middleware(DevLoggingMiddleware, service_name="context-engine")


def _register_trace_id_middleware(app: FastAPI) -> None:
    @app.middleware("http")
    async def add_trace_id(request: Request, call_next):
        request.state.trace_id = str(uuid.uuid4())
        try:
            async with admission_controller.admit(request.url.path, method=request.method):
                response = await call_next(request)
        except AdmissionRejected:
            response = JSONResponse(
                status_code=503,
                content={
                    "success": False,
                    "error": {
                        "code": "CE_ADMISSION_LIMIT_REACHED",
                        "message": "Context Engine is at its configured concurrent request limit. Retry shortly.",
                    },
                },
                headers={"Retry-After": str(admission_controller.retry_after_seconds)},
            )
        response.headers["X-Trace-Id"] = request.state.trace_id
        return response
