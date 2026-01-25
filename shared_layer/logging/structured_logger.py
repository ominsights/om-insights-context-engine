# shared_layer/logging/structured_logger.py
"""Centralized structured logger with automatic context injection.

This module provides StructuredLogger, the core logging component that outputs
JSON-formatted logs with automatic trace_id, business_id, session_id injection
and sensitive data filtering.

Usage:
    logger = StructuredLogger("context-engine")
    logger.info("Processing request", query="What is sales?")
    
    # Output:
    # {"timestamp": "2025-01-01T12:00:00Z", "level": "INFO", 
    #  "service": "context-engine", "trace_id": "abc-123",
    #  "message": "Processing request", "query": "What is sales?",
    #  "location": "handler.py:process_request:42"}
"""

import json
import logging
import os
import sys
import traceback
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from shared_layer.logging.context import LogContext
from shared_layer.logging.filters import SensitiveDataFilter


class StructuredLogger:
    """Centralized structured logger with automatic context injection.
    
    Features:
    - JSON output for log aggregation (CloudWatch, ELK, etc.)
    - Automatic trace_id, business_id, session_id injection from LogContext
    - Sensitive data filtering
    - Consistent field ordering
    - Configurable log levels via environment variable
    
    Usage:
        logger = StructuredLogger("context-engine")
        logger.info("Processing request", query="What is sales?")
        
        # Or use singleton factory
        logger = StructuredLogger.get_logger("context-engine")
    """
    
    _instances: Dict[str, "StructuredLogger"] = {}
    
    def __init__(
        self,
        service: Optional[str] = None,
        level: Optional[str] = None,
        filter_sensitive: bool = True
    ):
        """Initialize the structured logger.
        
        Args:
            service: Service name for log entries (default: SERVICE_NAME env var)
            level: Log level (default: LOG_LEVEL env var or INFO)
            filter_sensitive: Whether to filter sensitive data (default: True)
        """
        self.service = service or os.environ.get("SERVICE_NAME", "service_undefined")
        self.level = self._parse_level(level or os.environ.get("LOG_LEVEL", "INFO"))
        self.filter = SensitiveDataFilter() if filter_sensitive else None
        
        # Configure Python logging to not duplicate
        logging.basicConfig(level=self.level, format="%(message)s", stream=sys.stdout)
    
    @classmethod
    def get_logger(cls, service: Optional[str] = None) -> "StructuredLogger":
        """Get or create a logger instance (singleton per service).
        
        Args:
            service: Service name (default: SERVICE_NAME env var)
            
        Returns:
            StructuredLogger instance for the service
        """
        service = service or os.environ.get("SERVICE_NAME", "service_undefined")
        if service not in cls._instances:
            cls._instances[service] = cls(service=service)
        return cls._instances[service]
    
    @classmethod
    def reset_instances(cls) -> None:
        """Reset all logger instances (useful for testing)."""
        cls._instances.clear()
    
    def _parse_level(self, level: str) -> int:
        """Parse log level string to logging constant.
        
        Args:
            level: Level string (DEBUG, INFO, WARNING, ERROR)
            
        Returns:
            logging module level constant
        """
        levels = {
            "DEBUG": logging.DEBUG,
            "INFO": logging.INFO,
            "WARNING": logging.WARNING,
            "WARN": logging.WARNING,
            "ERROR": logging.ERROR,
        }
        return levels.get(level.upper(), logging.INFO)
    
    def set_level(self, level: str) -> None:
        """Set log level at runtime.
        
        Args:
            level: Level string (DEBUG, INFO, WARNING, ERROR)
        """
        self.level = self._parse_level(level)
    
    def _should_log(self, level: int) -> bool:
        """Check if message should be logged at this level.
        
        Args:
            level: logging module level constant
            
        Returns:
            True if message should be logged
        """
        return level >= self.level
    
    def _get_location(self, stack_level: int = 4) -> str:
        """Get caller location as filename:function:line.
        
        Args:
            stack_level: How many frames to go up the stack
            
        Returns:
            Location string in format "filename:function:line"
        """
        try:
            frame = sys._getframe(stack_level)
            filename = os.path.basename(frame.f_code.co_filename)
            return f"{filename}:{frame.f_code.co_name}:{frame.f_lineno}"
        except (ValueError, AttributeError):
            return "unknown"
    
    def _build_log_entry(
        self,
        level: str,
        message: str,
        stack_level: int = 4,
        exc_info: Optional[Exception] = None,
        **extra: Any
    ) -> Dict[str, Any]:
        """Build structured log entry with context.
        
        Args:
            level: Level string (DEBUG, INFO, WARNING, ERROR)
            message: Log message
            stack_level: Stack frames to skip for location
            exc_info: Optional exception to include
            **extra: Additional fields to include
            
        Returns:
            Dictionary ready for JSON serialization
        """
        # Get context
        ctx = LogContext.get_dict()
        
        # Build entry with consistent field order
        entry: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": level,
            "service": self.service,
            "trace_id": ctx.get("trace_id", "unknown"),
            "message": message,
            "location": self._get_location(stack_level),
        }
        
        # Add context fields
        if ctx.get("business_id"):
            entry["business_id"] = ctx["business_id"]
        if ctx.get("session_id"):
            entry["session_id"] = ctx["session_id"]
        if ctx.get("component"):
            entry["component"] = ctx["component"]
        
        # Add extra fields (skip None values and already-present keys)
        for key, value in extra.items():
            if key not in entry and value is not None:
                entry[key] = value
        
        # Add exception info
        if exc_info:
            entry["exception"] = {
                "type": type(exc_info).__name__,
                "message": str(exc_info),
                "traceback": traceback.format_exc()
            }
        
        # Filter sensitive data
        if self.filter:
            entry = self.filter.filter_dict(entry)
        
        return entry
    
    def _log(
        self,
        level: int,
        level_name: str,
        message: str,
        exc_info: Optional[Exception] = None,
        **extra: Any
    ) -> None:
        """Internal log method.
        
        Args:
            level: logging module level constant
            level_name: Level string for output
            message: Log message
            exc_info: Optional exception
            **extra: Additional fields
        """
        if not self._should_log(level):
            return
        
        entry = self._build_log_entry(
            level_name,
            message,
            stack_level=5,
            exc_info=exc_info,
            **extra
        )
        
        # Output as JSON
        print(json.dumps(entry, default=str), flush=True)
    
    def debug(self, message: str, **extra: Any) -> None:
        """Log at DEBUG level.
        
        Args:
            message: Log message
            **extra: Additional fields to include
        """
        self._log(logging.DEBUG, "DEBUG", message, **extra)
    
    def info(self, message: str, **extra: Any) -> None:
        """Log at INFO level.
        
        Args:
            message: Log message
            **extra: Additional fields to include
        """
        self._log(logging.INFO, "INFO", message, **extra)
    
    def warning(self, message: str, **extra: Any) -> None:
        """Log at WARNING level.
        
        Args:
            message: Log message
            **extra: Additional fields to include
        """
        self._log(logging.WARNING, "WARNING", message, **extra)
    
    def error(
        self,
        message: str,
        exc_info: Optional[Exception] = None,
        **extra: Any
    ) -> None:
        """Log at ERROR level with optional exception.
        
        Args:
            message: Log message
            exc_info: Optional exception to include with traceback
            **extra: Additional fields to include
        """
        self._log(logging.ERROR, "ERROR", message, exc_info=exc_info, **extra)
    
    def exception(
        self,
        message: str,
        exc: Optional[Exception] = None,
        **extra: Any
    ) -> None:
        """Log exception with traceback.
        
        Args:
            message: Log message
            exc: Exception to log (default: current exception from sys.exc_info)
            **extra: Additional fields to include
        """
        exc = exc or sys.exc_info()[1]
        self.error(message, exc_info=exc, **extra)
