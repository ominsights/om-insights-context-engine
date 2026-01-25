# shared_layer/logging/decorators.py
"""Operation logging decorator for automatic entry/exit/timing logging.

This module provides the @log_operation decorator that automatically logs
function entry, exit with duration, and exceptions without boilerplate code.

Usage:
    @log_operation(component="MCPClient")
    async def run_tools(self, context):
        ...
    
    # Logs:
    # {"message": "Starting run_tools", "component": "MCPClient", ...}
    # {"message": "Completed run_tools", "duration_ms": 150, ...}
"""

import asyncio
import functools
import time
from typing import Any, Callable, Optional, TypeVar

from shared_layer.logging.structured_logger import StructuredLogger
from shared_layer.logging.context import LogContext

F = TypeVar("F", bound=Callable[..., Any])


def log_operation(
    component: Optional[str] = None,
    log_args: bool = False,
    log_result: bool = False,
    level: str = "INFO"
) -> Callable[[F], F]:
    """Decorator for automatic operation logging.
    
    Logs function entry, exit with duration, and exceptions.
    Supports both sync and async functions and preserves function metadata.
    
    Args:
        component: Component name for context (e.g., "MCPClient", "PromptBuilder")
        log_args: Whether to log function arguments (be careful with sensitive data)
        log_result: Whether to log function result (be careful with large data)
        level: Log level for entry/exit logs (default: INFO)
    
    Returns:
        Decorated function with automatic logging
    
    Usage:
        @log_operation(component="MCPClient")
        async def run_tools(self, context):
            ...
        
        @log_operation(component="PromptBuilder", log_args=True)
        def build_prompt(self, query: str):
            ...
    
    Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 4.6
    """
    def decorator(func: F) -> F:
        logger = StructuredLogger.get_logger()
        op_name = func.__name__
        
        @functools.wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            # Set component in context if provided
            if component:
                LogContext.set(component=component)
            
            # Build log extras
            extras: dict[str, Any] = {"operation": op_name}
            if component:
                extras["component"] = component
            if log_args:
                extras["args"] = _safe_repr(args[1:] if args else args)  # Skip self
                extras["kwargs"] = _safe_repr(kwargs)
            
            # Log entry
            _log_at_level(logger, level, f"Starting {op_name}", **extras)
            
            start_time = time.perf_counter()
            try:
                result = await func(*args, **kwargs)
                duration_ms = (time.perf_counter() - start_time) * 1000
                
                # Log success
                success_extras = {**extras, "duration_ms": round(duration_ms, 2)}
                if log_result:
                    success_extras["result"] = _safe_repr(result)
                _log_at_level(logger, level, f"Completed {op_name}", **success_extras)
                
                return result
            except Exception as e:
                duration_ms = (time.perf_counter() - start_time) * 1000
                logger.error(
                    f"Failed {op_name}",
                    exc_info=e,
                    duration_ms=round(duration_ms, 2),
                    **extras
                )
                raise
        
        @functools.wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            # Set component in context if provided
            if component:
                LogContext.set(component=component)
            
            # Build log extras
            extras: dict[str, Any] = {"operation": op_name}
            if component:
                extras["component"] = component
            if log_args:
                extras["args"] = _safe_repr(args[1:] if args else args)  # Skip self
                extras["kwargs"] = _safe_repr(kwargs)
            
            # Log entry
            _log_at_level(logger, level, f"Starting {op_name}", **extras)
            
            start_time = time.perf_counter()
            try:
                result = func(*args, **kwargs)
                duration_ms = (time.perf_counter() - start_time) * 1000
                
                # Log success
                success_extras = {**extras, "duration_ms": round(duration_ms, 2)}
                if log_result:
                    success_extras["result"] = _safe_repr(result)
                _log_at_level(logger, level, f"Completed {op_name}", **success_extras)
                
                return result
            except Exception as e:
                duration_ms = (time.perf_counter() - start_time) * 1000
                logger.error(
                    f"Failed {op_name}",
                    exc_info=e,
                    duration_ms=round(duration_ms, 2),
                    **extras
                )
                raise
        
        # Return appropriate wrapper based on function type
        if asyncio.iscoroutinefunction(func):
            return async_wrapper  # type: ignore
        return sync_wrapper  # type: ignore
    
    return decorator


def _log_at_level(logger: StructuredLogger, level: str, message: str, **kwargs: Any) -> None:
    """Log at specified level.
    
    Args:
        logger: StructuredLogger instance
        level: Level string (DEBUG, INFO, WARNING, ERROR)
        message: Log message
        **kwargs: Additional fields to include
    """
    level_map = {
        "DEBUG": logger.debug,
        "INFO": logger.info,
        "WARNING": logger.warning,
        "ERROR": logger.error,
    }
    log_func = level_map.get(level.upper(), logger.info)
    log_func(message, **kwargs)


def _safe_repr(obj: Any, max_length: int = 200) -> str:
    """Safe string representation with length limit.
    
    Args:
        obj: Object to represent
        max_length: Maximum length of output string
        
    Returns:
        String representation, truncated if necessary
    """
    try:
        s = repr(obj)
        if len(s) > max_length:
            return s[:max_length] + "..."
        return s
    except Exception:
        return "<unrepresentable>"
