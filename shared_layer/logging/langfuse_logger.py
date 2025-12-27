"""
Langfuse v3 tracing utilities for LangChain/LangGraph

.. deprecated::
    This module is deprecated and will be removed in a future version.
    The OmInsights platform has moved to a simpler centralized logging framework
    that does not depend on Langfuse for core functionality.
    
    Please migrate to the new centralized logging framework:
    
    # Old usage (deprecated):
    from shared_layer.logging.langfuse_logger import LangfuseTracing
    LangfuseTracing.init_from_env()
    with LangfuseTracing.start_trace(name="my-trace") as span:
        ...
    
    # New usage (recommended):
    from shared_layer.logging import StructuredLogger, LogContext, log_operation
    
    # Set context for automatic trace correlation
    LogContext.set(trace_id="my-trace-id", business_id="biz-1")
    
    # Use structured logger
    logger = StructuredLogger.get_logger("my-service")
    logger.info("Processing request", extra_field="value")
    
    # Or use decorator for automatic entry/exit logging
    @log_operation(component="MyComponent")
    async def my_function():
        ...

The new StructuredLogger provides:
- Automatic trace_id, business_id, session_id context propagation
- JSON structured output for log aggregation (CloudWatch, ELK, etc.)
- Sensitive data filtering
- Operation logging decorator (@log_operation)
- FastAPI middleware integration (LoggingMiddleware)
- No external service dependencies

If Langfuse tracing is needed in the future, it should be added as an optional
plugin rather than a core dependency.

Legacy Usage patterns (deprecated):
----------------------------------
1) App startup (once):
    LangfuseTracing.init_from_env()

2) In your service layer:
    handler = LangfuseTracing.langchain_handler()
    config = LangfuseTracing.build_chain_config(
        handler=handler,
        user_id=ctx.user_id,
        session_id=ctx.session_id,
        tags=["sales", "omni-insights"]
    )
    result = chain.invoke(payload, config=config)

3) To group multiple chain calls in a single trace/span:
    with LangfuseTracing.start_trace(name="sales-query", user_id=..., input=payload) as span:
        result = chain.invoke(payload, config=LangfuseTracing.build_chain_config(handler))
        span.update_trace(output={"result": result.content})

4) Add a deterministic trace id (cross-system request_id):
    trace_id = LangfuseTracing.create_trace_id(seed=external_req_id)
    with LangfuseTracing.start_trace(name="pipeline", trace_id=trace_id):
        ...

5) Score the trace (user feedback or eval):
    LangfuseTracing.score_current_trace(name="user-feedback", value=1, comment="Looks good")

6) For short-lived workers:
    LangfuseTracing.flush()
    LangfuseTracing.shutdown()
"""

from __future__ import annotations
import os
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional
from langfuse import Langfuse, get_client
from langfuse.langchain import CallbackHandler
import logging

# Emit deprecation warning when this module is imported
warnings.warn(
    "shared_layer.logging.langfuse_logger is deprecated and will be removed in a future version. "
    "Use 'from shared_layer.logging import StructuredLogger, LogContext, log_operation' instead. "
    "See module docstring for migration guide.",
    DeprecationWarning,
    stacklevel=2
)

logger = logging.getLogger(__name__)


# -----------------------
# Configuration container
# -----------------------

@dataclass(frozen=True)
class LangfuseConfig:
    public_key: str
    secret_key: str
    host: str = "https://us.cloud.langfuse.com"  # or https://us.cloud.langfuse.com
    # Global settings must be on the Langfuse client (not handler) in v3:
    enabled: bool = True
    sample_rate: float = 1.0  # 0.0..1.0
    release: Optional[str] = None
    version: Optional[str] = None
    # Optional default trace attrs you want to stamp everywhere:
    default_tags: List[str] = field(default_factory=list)


# -----------------------
# Singleton style facade
# -----------------------

class LangfuseTracing:
    _initialized: bool = False

    # ---- Init ----

    @classmethod
    def init_from_env(cls) -> None:
        """
        Initialize Langfuse client from environment variables:

        LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY
        LANGFUSE_HOST (optional, defaults to cloud.eu)
        LANGFUSE_ENABLED ("0"/"1", default "1")
        LANGFUSE_SAMPLE_RATE (float string, default "1.0")
        LANGFUSE_RELEASE (optional)
        LANGFUSE_VERSION (optional)
        LANGFUSE_DEFAULT_TAGS (comma-separated, optional)
        """
        if cls._initialized:
            return

        public_key = os.environ.get("LANGFUSE_PUBLIC_KEY", "pk-lf-a542ae02-9dba-4a3a-9acb-41d807fe4d5f").strip()
        secret_key = os.environ.get("LANGFUSE_SECRET_KEY", "sk-lf-2604570e-9836-4e71-a480-aceb1d36e21e").strip()
        if not public_key or not secret_key:
            # Graceful no-op init to avoid crashes in non-observability environments
            # You can choose to raise instead if you want to hard-require Langfuse.
            logger.warning("Langfuse tracing not initialized, missing LANGFUSE_PUBLIC_KEY or LANGFUSE_SECRET_KEY")
            cls._initialized = True
            return

        host = os.environ.get("LANGFUSE_HOST", "https://us.cloud.langfuse.com").strip()
        enabled = os.environ.get("LANGFUSE_ENABLED", "1").strip() != "0"
        sample_rate = float(os.environ.get("LANGFUSE_SAMPLE_RATE", "1.0"))
        release = os.environ.get("LANGFUSE_RELEASE") or None
        version = os.environ.get("LANGFUSE_VERSION") or None
        default_tags = [
            t.strip() for t in os.environ.get("LANGFUSE_DEFAULT_TAGS", "").split(",") if t.strip()
        ]

        cfg = LangfuseConfig(
            public_key=public_key,
            secret_key=secret_key,
            host=host,
            enabled=enabled,
            sample_rate=sample_rate,
            release=release,
            version=version,
            default_tags=default_tags,
        )
        cls.init(cfg)

    @classmethod
    def init(cls, cfg: LangfuseConfig) -> None:
        """
        Initialize Langfuse with explicit config (use in DI if you prefer).
        Safe to call multiple times (first call wins).
        """
        if cls._initialized:
            return

        # The v3 SDK uses a singleton client behind the scenes.
        Langfuse(
            public_key=cfg.public_key,
            secret_key=cfg.secret_key,
            host=cfg.host,
            sample_rate=cfg.sample_rate,
            release=cfg.release,
        )
        cls._initialized = True

        # Optionally stash default tags for later merging
        cls._default_tags = tuple(cfg.default_tags)

    # ---- Handlers & config ----

    @staticmethod
    def langchain_handler() -> CallbackHandler:
        """
        Create a fresh Langfuse LangChain CallbackHandler.
        Safe to reuse per-request. Do NOT share across concurrent requests if
        you plan to read handler.last_trace_id (race risk).
        """
        return CallbackHandler()

    @classmethod
    def build_chain_config(
        cls,
        handler: CallbackHandler,
        *,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        tags: Optional[Iterable[str]] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Build the `config` dict for chain.invoke/run/call with correct metadata keys.

        Example:
            config = LangfuseTracing.build_chain_config(
                handler,
                user_id="u-123",
                session_id="s-abc",
                tags=["sales", "tenant-42"],
                extra_metadata={"tenant": "42"}
            )
            chain.invoke(input, config=config)
        """
        metadata: Dict[str, Any] = {}
        if user_id:
            metadata["langfuse_user_id"] = user_id
        if session_id:
            metadata["langfuse_session_id"] = session_id

        # Merge tags: default_tags + request tags
        merged_tags: List[str] = list(getattr(cls, "_default_tags", ()))
        if tags:
            merged_tags.extend([t for t in tags if t not in merged_tags])
        if merged_tags:
            metadata["langfuse_tags"] = merged_tags

        if extra_metadata:
            # Avoid overwriting reserved keys if provided
            for k, v in extra_metadata.items():
                if k not in ("langfuse_user_id", "langfuse_session_id", "langfuse_tags"):
                    metadata[k] = v

        return {"callbacks": [handler], "metadata": metadata}

    # ---- Spans / Traces ----

    @staticmethod
    def start_trace(
        *,
        name: str,
        trace_id: Optional[str] = None,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        tags: Optional[Iterable[str]] = None,
        input: Optional[Dict[str, Any]] = None,
    ):
        """
        Start a root span and make it the current tracing context.
        All LangChain runs invoked with a handler while this context is open
        will be nested in this trace.

        Example:
            with LangfuseTracing.start_trace(name="sales-query", user_id="u-1") as span:
                span.update_trace(input={"question": "..."} )
                chain.invoke(..., config=LangfuseTracing.build_chain_config(handler))
                span.update_trace(output={"answer": "..."})
        """
        langfuse = get_client()
        ctx = {"trace_context": {"trace_id": trace_id}} if trace_id else {}
        span_cm = langfuse.start_as_current_span(name=name, **ctx)

        # Decorate the CM to pre-stamp attrs on enter
        class _DecoratedSpanCM:
            def __enter__(self):
                self._span = span_cm.__enter__()
                # Stamp attributes
                if any([user_id, session_id, tags, input]):
                    self._span.update_trace(
                        user_id=user_id,
                        session_id=session_id,
                        tags=list(tags) if tags else None,
                        input=input,
                    )
                return self._span

            def __exit__(self, exc_type, exc, tb):
                return span_cm.__exit__(exc_type, exc, tb)

        return _DecoratedSpanCM()

    # ---- Deterministic IDs & scoring ----

    @staticmethod
    def create_trace_id(seed: str) -> str:
        """
        Deterministically create a trace id from an external seed (e.g., request_id).
        """
        return Langfuse.create_trace_id(seed=seed)

    @staticmethod
    def score_current_trace(
        *,
        name: str,
        value: float,
        data_type: str = "NUMERIC",
        comment: Optional[str] = None,
        string_value: Optional[str] = None,
    ) -> None:
        """
        Score the current trace (inside a start_trace context).
        data_type: "NUMERIC" | "BOOLEAN" | "STRING"
        """
        langfuse = get_client()
        if data_type == "STRING":
            langfuse.score_current_trace(name=name, value=string_value or "", data_type="STRING", comment=comment)
        else:
            langfuse.score_current_trace(name=name, value=value, data_type=data_type, comment=comment)

    # ---- Utilities for short-lived apps ----

    @staticmethod
    def flush() -> None:
        """
        Synchronously flush queued events to Langfuse (use sparingly).
        """
        get_client().flush()

    @staticmethod
    def shutdown() -> None:
        """
        Cleanly shut down background sender. Always call in short-lived jobs.
        """
        get_client().shutdown()

    # ---- Convenience helpers ----

    @staticmethod
    def last_trace_id(handler: CallbackHandler) -> Optional[str]:
        """
        Return last trace id created by this handler instance.
        NOTE: Do not rely on this across concurrent invocations reusing the same handler.
        """
        return getattr(handler, "last_trace_id", None)