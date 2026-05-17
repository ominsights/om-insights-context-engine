"""Shared FastAPI auth dependencies for Context Engine routes."""

import os

from fastapi import Header, HTTPException

_CE_API_KEY = os.environ.get("CE_API_KEY", "")


async def verify_api_key(x_api_key: str = Header(default="", alias="X-API-Key")):
    """
    Verify the caller provided a valid API key.

    In production (CE_API_KEY is set): rejects requests without a matching key.
    In local dev (CE_API_KEY is empty): allows all requests.
    """
    if _CE_API_KEY and x_api_key != _CE_API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized - missing or invalid X-API-Key header")
