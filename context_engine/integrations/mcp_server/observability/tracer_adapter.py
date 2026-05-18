# context_engine/integrations/mcp_server/observability/tracer_adapter.py
"""
Tracer adapters for MCP Server integration observability.

This module provides tracer implementations that conform to the Tracer protocol
defined in context_engine/integrations/mcp_server/protocols.py.

The StructuredLogTracer is the recommended implementation, using the centralized
logging framework for trace correlation.
"""

import time
from typing import Any, Optional, Dict

from context_engine.integrations.mcp_server.protocols import Tracer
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
		self._logger=StructuredLogger.get_logger(service or "mcp-client")
		self._current_trace: Optional[Dict[str, Any]]=None
		self._start_time: Optional[float]=None
	
	def start(self, name: str, **kwargs) -> "StructuredLogTracer":
		"""
		Start a new trace span.
		
		Args:
			name: Name of the trace/operation
			**kwargs: Additional context (trace_id, user_id, session_id, etc.)
			
		Returns:
			Self for method chaining
		"""
		self._start_time=time.perf_counter()
		self._current_trace={"name": name, "start_time": self._start_time, **kwargs}
		
		# Set LogContext for automatic trace correlation
		trace_id=kwargs.get("trace_id")
		user_id=kwargs.get("user_id")
		session_id=kwargs.get("session_id")
		
		if trace_id or user_id or session_id:
			LogContext.set(trace_id=trace_id, session_id=session_id, component="MCPServerToolStageAdapter")
		
		# Log trace start
		self._logger.info(f"Trace started: {name}", operation=name,
						  **{k: v for k, v in kwargs.items() if k not in ("input",)}# Don't log potentially large input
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
			log_kwargs={k: v for k, v in kwargs.items() if k not in ("output", "result")}
			if log_kwargs:
				self._logger.debug(f"Trace updated: {self._current_trace.get('name', 'unknown')}", **log_kwargs)
	
	def flush(self) -> None:
		"""
		Complete and flush the current trace.
		
		Logs the trace completion with duration and clears the trace state.
		"""
		if self._current_trace and self._start_time:
			duration_ms=(time.perf_counter() - self._start_time) * 1000
			
			self._logger.info(f"Trace completed: {self._current_trace.get('name', 'unknown')}",
							  operation=self._current_trace.get("name"), duration_ms=round(duration_ms, 2))
		
		# Clear trace state
		self._current_trace=None
		self._start_time=None


# Default tracer - use StructuredLogTracer
DefaultTracer=StructuredLogTracer
