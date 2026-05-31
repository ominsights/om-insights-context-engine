import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from context_engine.security.admission_control import (
    AdmissionRejected,
    AdmissionController,
)
from context_engine.security.request_guards import require_concrete_user_identity


def test_request_guard_rejects_missing_user_id():
    request = SimpleNamespace(
        business_id="biz-1",
        user_id=None,
        request_id="req-1",
    )

    with pytest.raises(HTTPException) as exc_info:
        require_concrete_user_identity(request, route_name="conversational_query")

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail["code"] == "CE_IDENTITY_REQUIRED"
    assert exc_info.value.detail["missing_fields"] == ["user_id"]


def test_request_guard_accepts_concrete_identity():
    request = SimpleNamespace(
        business_id="biz-1",
        user_id="user-1",
        request_id="req-1",
    )

    require_concrete_user_identity(request, route_name="conversational_query")


@pytest.mark.asyncio
async def test_admission_controller_rejects_when_limit_is_full():
    controller = AdmissionController()
    controller.configure(
        enabled=True,
        max_concurrent_requests=1,
        retry_after_seconds=2,
        protected_path_prefixes=["/v1/context-engine"],
    )

    async with controller.admit("/v1/context-engine"):
        with pytest.raises(AdmissionRejected):
            async with controller.admit("/v1/context-engine"):
                pass


@pytest.mark.asyncio
async def test_admission_controller_ignores_unprotected_paths():
    controller = AdmissionController()
    controller.configure(
        enabled=True,
        max_concurrent_requests=1,
        retry_after_seconds=2,
        protected_path_prefixes=["/v1/context-engine"],
    )

    async with controller.admit("/ping"):
        async with controller.admit("/ping"):
            await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_admission_controller_exempts_options_preflight():
    controller = AdmissionController()
    controller.configure(
        enabled=True,
        max_concurrent_requests=1,
        retry_after_seconds=2,
        protected_path_prefixes=["/v1/context-engine"],
    )

    async with controller.admit("/v1/context-engine"):
        async with controller.admit("/v1/context-engine", method="OPTIONS"):
            await asyncio.sleep(0)
