# context_engine/observability/telemetry_coordinator.py
"""
Centralized Telemetry Coordinator for logging, metrics, and tracing.

This module provides a single point of control for all observability concerns:
- Structured logging with consistent metadata
- Performance metrics collection
- Distributed tracing via LogContext (trace_id correlation)
- Error tracking and debugging

Note: This module has been updated to use the centralized logging framework
(StructuredLogger, LogContext) instead of Langfuse. The track_request context
manager continues to work but now uses LogContext for trace correlation.

Usage:
    telemetry = TelemetryCoordinator(...)
    
    # Start request tracking
    with telemetry.track_request(request) as tracker:
        # Log stage completion
        tracker.log_stage("context_loading", duration=0.045, metadata={"sources": 3})
        
        # Record metrics
        tracker.record_metric("cache_hit", value=True)
        
        # Complete request
        tracker.complete(response="...", status="success")
"""

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List

from context_engine.metrics.performance_metrics import PerformanceMetrics
from shared_layer.logging import StructuredLogger, LogContext


# Get structured logger instance
logger = StructuredLogger.get_logger("context-engine")


@dataclass
class RequestContext:
    """
    Context for a single request with all relevant metadata.
    """
    trace_id: str
    business_id: str
    session_id: str
    conversation_id: Optional[str] = None
    user_id: Optional[str] = None
    query: Optional[str] = None
    start_time: float = field(default_factory=time.time)

    # Accumulated metrics
    stage_timings: Dict[str, float] = field(default_factory=dict)
    stage_metadata: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)
    errors: List[Dict[str, Any]] = field(default_factory=list)

    def to_log_context(self) -> Dict[str, Any]:
        """Convert to structured logging context."""
        return {
            "trace_id": self.trace_id,
            "business_id": self.business_id,
            "session_id": self.session_id,
            "conversation_id": self.conversation_id,
            "user_id": self.user_id,
        }


class RequestTracker:
    """
    Tracks a single request through its lifecycle.
    
    Provides methods to log stages, record metrics, and complete the request.
    All logging and metrics are automatically enriched with request context
    via LogContext.
    """

    def __init__(
        self,
        context: RequestContext,
        performance_metrics: Optional[PerformanceMetrics]
    ):
        self.context = context
        self.performance_metrics = performance_metrics
        self._stage_start_times: Dict[str, float] = {}

    def log_stage(
        self,
        stage: str,
        status: str = "complete",
        duration: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
        level: str = "info"
    ) -> None:
        """
        Log completion of a processing stage.
        
        Args:
            stage: Stage name (e.g., "context_loading", "tool_execution")
            status: Stage status ("complete", "failed", "skipped")
            duration: Stage duration in seconds (auto-calculated if not provided)
            metadata: Additional stage-specific metadata
            level: Log level ("debug", "info", "warning", "error")
        """
        # Calculate duration if not provided
        if duration is None and stage in self._stage_start_times:
            duration = time.time() - self._stage_start_times[stage]

        # Store timing
        if duration is not None:
            self.context.stage_timings[stage] = duration

        # Store metadata
        if metadata:
            self.context.stage_metadata[stage] = metadata

        # Build log extras
        log_extra = {
            "stage": stage,
            "status": status,
            "duration": duration,
            **(metadata or {})
        }

        # Log at appropriate level using StructuredLogger
        log_func = getattr(logger, level, logger.info)
        log_func(f"Stage: {stage} - {status}", **log_extra)

    def start_stage(self, stage: str) -> None:
        """
        Mark the start of a processing stage for automatic duration tracking.
        
        Args:
            stage: Stage name
        """
        self._stage_start_times[stage] = time.time()

    def end_stage(
        self,
        stage: str,
        status: str = "complete",
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Mark the end of a processing stage and log it.
        
        Args:
            stage: Stage name
            status: Stage status
            metadata: Additional metadata
        """
        self.log_stage(stage, status=status, metadata=metadata)

    def record_metric(self, key: str, value: Any) -> None:
        """
        Record a metric for this request.
        
        Args:
            key: Metric name (e.g., "cache_hit", "tool_count", "token_usage")
            value: Metric value
        """
        self.context.metrics[key] = value

    def log_error(
        self,
        error: Exception,
        stage: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Log an error with full context.
        
        Args:
            error: Exception that occurred
            stage: Stage where error occurred
            context: Additional error context
        """
        error_info = {
            "error_type": type(error).__name__,
            "error_message": str(error),
            "stage": stage,
            **(context or {})
        }

        self.context.errors.append(error_info)

        logger.error(
            f"Error in {stage or 'unknown stage'}: {error}",
            exc_info=error,
            **error_info
        )

    def complete(
        self,
        response: Optional[str] = None,
        status: str = "success",
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Mark request as complete and persist all metrics.
        
        Args:
            response: Final response text
            status: Request status ("success", "error", "timeout")
            metadata: Additional completion metadata
        """
        total_time = time.time() - self.context.start_time
        self.context.stage_timings["total_time"] = total_time

        # Log completion
        logger.info(
            f"Request completed: {status}",
            status=status,
            total_time=total_time,
            response_length=len(response) if response else 0,
            stage_count=len(self.context.stage_timings),
            error_count=len(self.context.errors),
            **(metadata or {})
        )

        # Persist metrics to Redis if enabled
        if self.performance_metrics:
            try:
                import asyncio

                # Extract standard metrics
                cache_hit = self.context.metrics.get("cache_hit", False)
                token_usage = self.context.metrics.get(
                    "token_usage",
                    {"input": 0, "output": 0, "total": 0}
                )
                compression_ratio = self.context.metrics.get("compression_ratio")

                # Record asynchronously (fire and forget)
                asyncio.create_task(
                    self.performance_metrics.record_request(
                        session_id=self.context.session_id,
                        stage_timings=self.context.stage_timings,
                        cache_hit=cache_hit,
                        token_usage=token_usage,
                        compression_ratio=compression_ratio
                    )
                )
            except Exception as e:
                logger.warning(f"Failed to record metrics: {e}")


class TelemetryCoordinator:
    """
    Centralized coordinator for all observability concerns.
    
    This coordinator provides a single interface for:
    - Structured logging with consistent metadata via StructuredLogger
    - Performance metrics collection
    - Distributed tracing via LogContext (trace_id correlation)
    - Error tracking
    
    All telemetry is automatically enriched with request context
    (trace_id, business_id, session_id) for easy correlation in dashboards.
    
    Note: This class no longer depends on Langfuse. Trace correlation is now
    handled via LogContext which automatically injects trace_id into all logs.
    """

    def __init__(
        self,
        performance_metrics: Optional[PerformanceMetrics] = None,
        langfuse_enabled: bool = False,  # Deprecated parameter, kept for backward compatibility
        min_log_level: str = "INFO"
    ):
        """
        Initialize the Telemetry Coordinator.
        
        Args:
            performance_metrics: Optional PerformanceMetrics instance for Redis-backed metrics
            langfuse_enabled: DEPRECATED - This parameter is ignored. Langfuse integration
                has been removed in favor of the centralized logging framework.
            min_log_level: Minimum log level to emit ("DEBUG", "INFO", "WARNING", "ERROR")
        """
        self.performance_metrics = performance_metrics
        
        # Langfuse is no longer used - log a warning if someone tries to enable it
        if langfuse_enabled:
            logger.warning(
                "langfuse_enabled parameter is deprecated and ignored. "
                "Langfuse integration has been removed. Use StructuredLogger and "
                "LogContext for trace correlation instead."
            )
        self.langfuse_enabled = False  # Always disabled

        # Set log level
        if min_log_level:
            logger.set_level(min_log_level)

        logger.info("TelemetryCoordinator initialized with centralized logging framework")

    @contextmanager
    def track_request(self, request: Any, trace_id: Optional[str] = None):
        """
        Context manager for tracking a complete request lifecycle.
        
        This sets up LogContext with trace_id, business_id, and session_id so that
        all logs within this context automatically include these fields.
        
        Usage:
            with telemetry.track_request(request) as tracker:
                tracker.start_stage("loading")
                # ... do work ...
                tracker.end_stage("loading", metadata={"items": 5})
                
                tracker.record_metric("cache_hit", True)
                
                tracker.complete(response="...", status="success")
        
        Args:
            request: Request object with business_id, session_id, etc.
            trace_id: Optional trace ID (auto-generated if not provided)
            
        Yields:
            RequestTracker: Tracker for this request
        """
        # Extract request metadata
        trace_id = trace_id or self._generate_trace_id()
        business_id = getattr(request, "business_id", "unknown")
        session_id = getattr(request, "session_id", "unknown")
        conversation_id = getattr(request, "conversation_id", None)
        user_id = getattr(request, "user_id", None)
        query = getattr(request, "query", None)

        # Create request context
        context = RequestContext(
            trace_id=trace_id,
            business_id=business_id,
            session_id=session_id,
            conversation_id=conversation_id,
            user_id=user_id,
            query=query
        )

        # Set LogContext for automatic trace correlation in all logs
        LogContext.set(
            trace_id=trace_id,
            business_id=business_id,
            session_id=session_id,
            user_id=user_id,
            conversation_id=conversation_id
        )

        # Log request start
        logger.info(
            "Request started",
            query_length=len(query) if query else 0
        )

        # Create tracker
        tracker = RequestTracker(
            context=context,
            performance_metrics=self.performance_metrics
        )

        try:
            yield tracker
        except Exception as e:
            # Log uncaught exception
            tracker.log_error(e, stage="request_processing")
            raise
        finally:
            # Clear LogContext at request end
            LogContext.clear()

    def log_event(
        self,
        event: str,
        level: str = "info",
        metadata: Optional[Dict[str, Any]] = None,
        business_id: Optional[str] = None,
        session_id: Optional[str] = None
    ) -> None:
        """
        Log a standalone event (not tied to a request).
        
        Args:
            event: Event description
            level: Log level ("debug", "info", "warning", "error")
            metadata: Additional event metadata
            business_id: Optional business ID for context
            session_id: Optional session ID for context
        """
        # Temporarily set context if provided
        if business_id or session_id:
            LogContext.set(business_id=business_id, session_id=session_id)

        log_extra = {"event": event, **(metadata or {})}

        log_func = getattr(logger, level, logger.info)
        log_func(event, **log_extra)

    @staticmethod
    def _generate_trace_id() -> str:
        """Generate a unique trace ID."""
        import uuid
        return f"trace-{uuid.uuid4().hex[:16]}"

    def flush(self) -> None:
        """
        Flush all pending telemetry data.
        
        Note: With the centralized logging framework, logs are written immediately
        to stdout. This method is kept for backward compatibility but is now a no-op.
        """
        # No-op - StructuredLogger writes immediately to stdout
        logger.debug("Telemetry flush called (no-op with centralized logging)")

    def shutdown(self) -> None:
        """
        Shutdown telemetry coordinator and cleanup resources.
        
        Note: With the centralized logging framework, there are no background
        processes to shut down. This method is kept for backward compatibility.
        """
        logger.info("TelemetryCoordinator shutdown complete")
