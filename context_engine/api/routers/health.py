# context_engine/api/routers/health.py
"""Health and version endpoints."""

from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/health")
def health_check():
    """Health check endpoint."""
    return {"status": "ok"}


@router.get("/version")
def version():
    """Version information."""
    return {"service": "OmInsights Context Engine", "version": "2.1.0"}
