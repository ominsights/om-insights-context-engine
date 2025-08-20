# context_engine/client/mcp/tracer_adapter.py
from typing import Any
from context_engine.client.mcp.interfaces.interfaces import Tracer
from shared_layer.logging.langfuse_logger import LangfuseTracing


class LangfuseTracer(Tracer):
    def __init__(self) -> None:
        LangfuseTracing.init_from_env()
        self._span = None

    def start(self, name: str, **kwargs):
        self._span = LangfuseTracing.start_trace(name=name, **kwargs)
        return self._span

    def update(self, **kwargs):
        if self._span: self._span.update_trace(**kwargs)

    def flush(self):
        try: LangfuseTracing.flush()
        except Exception: pass