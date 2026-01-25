# context_engine/client/mcp/observability/tracer_adapter.py
"""
Tracer adapters for MCP client observability.

This module provides tracer implementations that conform to the Tracer protocol
defined in context_engine/client/mcp/interfaces/interfaces.py.

The StructuredLogTracer is the recommended implementation, using the centralized
logging framework for trace correlation.

Note: The LangfuseTracer has been deprecated. Use StructuredLogTracer instead.
"""

from typing import Any, Optional, Dict
import time
import warnings

from context_engine.client.mcp.interfaces.interfaces import Tracer
from shared_layer.logging import StructuredLogger, LogContext


class StructuredLogTracer(Tracer):
    """
    Tracer implementation using the centralized logging framework.
    
    This tracer uses StructuredLogger and LogContext for trace correlation,
    providing automatic trace_id injection into all logs within a trace span.
    
    Usage:
        tracer = StructuredLogTracer()
        tracer.start("mcp_tool_execution", trace_id="abc-123")
        # ... do work ...
        tracer.update(tool_count=5, duration_ms=150)
        tracer.flush()
    """
    
    def __init__(self, service: Optional[str] = None) -> None:
        """
        Initialize the tracer.
        
        Args:
            service: Service name for log entries (default: "mcp-client")
        """
        self._logger = StructuredLogger.get_logger(service or "mcp-client")
        self._current_trace: Optional[Dict[str, Any]] = None
        self._start_time: Optional[float] = None
    
    def start(self, name: str, **kwargs) -> "StructuredLogTracer":
        """
        Start a new trace span.
        
        Args:
            name: Name of the trace/operation
            **kwargs: Additional context (trace_id, user_id, session_id, etc.)
            
        Returns:
            Self for method chaining
        """
        self._start_time = time.perf_counter()
        self._current_trace = {
            "name": name,
            "start_time": self._start_time,
            **kwargs
        }
        
        # Set LogContext for automatic trace correlation
        trace_id = kwargs.get("trace_id")
        user_id = kwargs.get("user_id")
        session_id = kwargs.get("session_id")
        
        if trace_id or user_id or session_id:
            LogContext.set(
                trace_id=trace_id,
                session_id=session_id,
                component="MCPClient"
            )
        
        # Log trace start
        self._logger.info(
            f"Trace started: {name}",
            operation=name,
            **{k: v for k, v in kwargs.items() if k not in ("input",)}  # Don't log potentially large input
        )
        
        return self
    
    def update(self, **kwargs) -> None:
        """
        Update the current trace with additional metadata.
        
        Args:
            **kwargs: Metadata to add to the trace (output, metrics, etc.)
        """
        if self._current_trace:
            self._current_trace.update(kwargs)
            
            # Log significant updates (but not large outputs)
            log_kwargs = {k: v for k, v in kwargs.items() if k not in ("output", "result")}
            if log_kwargs:
                self._logger.debug(
                    f"Trace updated: {self._current_trace.get('name', 'unknown')}",
                    **log_kwargs
                )
    
    def flush(self) -> None:
        """
        Complete and flush the current trace.
        
        Logs the trace completion with duration and clears the trace state.
        """
        if self._current_trace and self._start_time:
            duration_ms = (time.perf_counter() - self._start_time) * 1000
            
            self._logger.info(
                f"Trace completed: {self._current_trace.get('name', 'unknown')}",
                operation=self._current_trace.get("name"),
                duration_ms=round(duration_ms, 2)
            )
        
        # Clear trace state
        self._current_trace = None
        self._start_time = None


class LangfuseTracer(Tracer):
    """
    DEPRECATED: Langfuse-based tracer implementation.
    
    This class is deprecated and will be removed in a future version.
    Use StructuredLogTracer instead for trace correlation.
    
    .. deprecated::
        Use :class:`StructuredLogTracer` instead. This class is maintained
        for backward compatibility only.
    """
    
    def __init__(self) -> None:
        warnings.warn(
            "LangfuseTracer is deprecated. Use StructuredLogTracer instead. "
            "The centralized logging framework provides trace correlation via LogContext.",
            DeprecationWarning,
            stacklevel=2
        )
        
        # Import Langfuse only if this deprecated class is used
        try:
            from shared_layer.logging.langfuse_logger import LangfuseTracing
            LangfuseTracing.init_from_env()
            self._langfuse_available = True
        except Exception as e:
            # Fall back to structured logging if Langfuse is not available
            self._langfuse_available = False
            self._fallback_tracer = StructuredLogTracer()
            StructuredLogger.get_logger().warning(
                f"Langfuse not available, falling back to StructuredLogTracer: {e}"
            )
        
        self._cm = None
        self._span = None

    def start(self, name: str, **kwargs):
        if not self._langfuse_available:
            return self._fallback_tracer.start(name, **kwargs)
        
        try:
            from shared_layer.logging.langfuse_logger import LangfuseTracing
            self._cm = LangfuseTracing.start_trace(name=name, **kwargs)
            self._span = self._cm.__enter__()
            return self._span
        except Exception:
            # Fall back to structured logging on error
            if not hasattr(self, '_fallback_tracer'):
                self._fallback_tracer = StructuredLogTracer()
            return self._fallback_tracer.start(name, **kwargs)

    def update(self, **kwargs):
        if not self._langfuse_available:
            if hasattr(self, '_fallback_tracer'):
                self._fallback_tracer.update(**kwargs)
            return
        
        if self._span:
            try:
                self._span.update_trace(**kwargs)
            except Exception:
                pass

    def flush(self):
        if not self._langfuse_available:
            if hasattr(self, '_fallback_tracer'):
                self._fallback_tracer.flush()
            return
        
        try:
            if self._cm:
                self._cm.__exit__(None, None, None)
                self._cm = None
                self._span = None
        finally:
            try:
                from shared_layer.logging.langfuse_logger import LangfuseTracing
                LangfuseTracing.flush()
            except Exception:
                pass


# Default tracer - use StructuredLogTracer
DefaultTracer = StructuredLogTracer
