"""In-process admission control for user-facing Context Engine routes."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import AsyncIterator, Iterable

from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine.admission")


class AdmissionRejected(Exception):
    """Raised when CE is already serving the configured request limit."""


@dataclass
class AdmissionController:
    """Small concurrency guard for CE pipeline entrypoints."""

    enabled: bool = False
    max_concurrent_requests: int = 50
    retry_after_seconds: int = 2
    protected_path_prefixes: tuple[str, ...] = ("/v1/context-engine",)
    _semaphore: asyncio.Semaphore = field(default_factory=lambda: asyncio.Semaphore(50))
    _configured_limit: int = 50

    def configure(
        self,
        *,
        enabled: bool,
        max_concurrent_requests: int,
        retry_after_seconds: int,
        protected_path_prefixes: Iterable[str],
    ) -> None:
        limit = max(1, int(max_concurrent_requests or 1))
        self.enabled = bool(enabled)
        self.max_concurrent_requests = limit
        self.retry_after_seconds = max(1, int(retry_after_seconds or 1))
        self.protected_path_prefixes = tuple(
            prefix for prefix in (str(value).strip() for value in protected_path_prefixes or []) if prefix
        ) or ("/v1/context-engine",)
        if limit != self._configured_limit:
            self._semaphore = asyncio.Semaphore(limit)
            self._configured_limit = limit
        logger.info(
            "Context Engine admission control configured",
            event="ce_admission_configured",
            enabled=self.enabled,
            max_concurrent_requests=self.max_concurrent_requests,
            retry_after_seconds=self.retry_after_seconds,
            protected_path_prefixes=list(self.protected_path_prefixes),
        )

    def applies_to(self, path: str, *, method: str | None = None) -> bool:
        if str(method or "").upper() == "OPTIONS":
            return False
        return bool(
            self.enabled
            and path
            and any(path.startswith(prefix) for prefix in self.protected_path_prefixes)
        )

    @asynccontextmanager
    async def admit(self, path: str, *, method: str | None = None) -> AsyncIterator[None]:
        if not self.applies_to(path, method=method):
            yield
            return

        if self._semaphore.locked():
            logger.warning(
                "Context Engine request rejected by admission control",
                event="ce_admission_rejected",
                path=path,
                max_concurrent_requests=self.max_concurrent_requests,
            )
            raise AdmissionRejected

        await self._semaphore.acquire()

        try:
            yield
        finally:
            self._semaphore.release()


admission_controller = AdmissionController()
