# context_engine/client/mcp/tracer_adapter.py
from typing import Any, Optional
from context_engine.client.mcp.interfaces.interfaces import Tracer
from shared_layer.logging.langfuse_logger import LangfuseTracing


class LangfuseTracer(Tracer):
    def __init__(self) -> None:
        LangfuseTracing.init_from_env()
        self._cm = None          # holds the context manager
        self._span = None        # holds the real span object after __enter__()

    def start(self, name: str, **kwargs):
        # Start CM and immediately enter it to get the real span object
        self._cm = LangfuseTracing.start_trace(name=name, **kwargs)
        self._span = self._cm.__enter__()   # <-- now _span has update_trace(...)
        return self._span

    def update(self, **kwargs):
        if self._span:
            self._span.update_trace(**kwargs)

    def flush(self):
        # Cleanly exit the CM and flush
        try:
            if self._cm:
                # __exit__(exc_type, exc, tb)
                self._cm.__exit__(None, None, None)
                self._cm = None
                self._span = None
        finally:
            try:
                LangfuseTracing.flush()
            except Exception:
                pass