# shared_layer/logging/context.py
"""Thread-safe and async-safe context storage for request-scoped logging data.

This module provides LogContext for automatic propagation of trace_id, business_id,
session_id, and other request-scoped data through the call stack without explicit passing.

Usage:
    # Set context at request start
    LogContext.set(trace_id="abc-123", business_id="biz-1")
    
    # Get current context anywhere in the call stack
    ctx = LogContext.get()
    print(ctx.trace_id)  # "abc-123"
    
    # Add extra data
    LogContext.set_extra("user_id", "user-123")
    
    # Clear at request end
    LogContext.clear()
"""

import contextvars
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

# Context variable for async-safe storage
_log_context: contextvars.ContextVar[Dict[str, Any]]=contextvars.ContextVar('log_context', default={})


@dataclass
class LogContextData:
	"""Data stored in log context."""
	trace_id: Optional[str]=None
	business_id: Optional[str]=None
	session_id: Optional[str]=None
	component: Optional[str]=None
	# MCP Server specific fields
	execution_id: Optional[str]=None
	tool_slug: Optional[str]=None
	query_id: Optional[str]=None
	extra: Dict[str, Any]=field(default_factory=dict)


class LogContext:
	"""Thread-safe and async-safe context for request-scoped logging data.
	
	Uses Python's contextvars for automatic propagation through async calls.
	Context is isolated per async task/thread, ensuring concurrent requests
	don't interfere with each other.
	
	Usage:
		# Set context at request start
		LogContext.set(trace_id="abc-123", business_id="biz-1")
		
		# Get current context anywhere in the call stack
		ctx = LogContext.get()
		print(ctx.trace_id)  # "abc-123"
		
		# Add extra data
		LogContext.set_extra("user_id", "user-123")
		
		# Clear at request end
		LogContext.clear()
	"""
	
	@classmethod
	def set(cls, trace_id: Optional[str] = None, business_id: Optional[str] = None, session_id: Optional[str] = None,
			component: Optional[str] = None, execution_id: Optional[str] = None, tool_slug: Optional[str] = None,
			query_id: Optional[str] = None, **extra: Any) -> None:
		"""Set context values. Only non-None values are updated.
		
		Args:
			trace_id: Unique identifier for request tracking
			business_id: Business/tenant identifier
			session_id: Session identifier
			component: Component name (e.g., "MCPClient", "PromptBuilder")
			execution_id: Tool execution identifier (MCP Server)
			tool_slug: Tool being executed (MCP Server)
			query_id: Query identifier for tracing
			**extra: Additional key-value pairs for request-specific data
		"""
		current=cls._get_dict()
		if trace_id is not None:
			current["trace_id"]=trace_id
		if business_id is not None:
			current["business_id"]=business_id
		if session_id is not None:
			current["session_id"]=session_id
		if component is not None:
			current["component"]=component
		if execution_id is not None:
			current["execution_id"]=execution_id
		if tool_slug is not None:
			current["tool_slug"]=tool_slug
		if query_id is not None:
			current["query_id"]=query_id
		if extra:
			current.setdefault("extra", {}).update(extra)
		_log_context.set(current)
	
	@classmethod
	def get(cls) -> LogContextData:
		"""Get current context as a dataclass.
		
		Returns:
			LogContextData with current context values
		"""
		data=cls._get_dict()
		return LogContextData(trace_id=data.get("trace_id"), business_id=data.get("business_id"),
			session_id=data.get("session_id"), component=data.get("component"),
			execution_id=data.get("execution_id"), tool_slug=data.get("tool_slug"),
			query_id=data.get("query_id"), extra=data.get("extra", {}))
	
	@classmethod
	def get_dict(cls) -> Dict[str, Any]:
		"""Get context as a flat dictionary for log injection.
		
		Returns:
			Dictionary with non-None context values, suitable for
			merging into log entries.
		"""
		data=cls._get_dict()
		result={}
		if data.get("trace_id"):
			result["trace_id"]=data["trace_id"]
		if data.get("business_id"):
			result["business_id"]=data["business_id"]
		if data.get("session_id"):
			result["session_id"]=data["session_id"]
		if data.get("component"):
			result["component"]=data["component"]
		if data.get("execution_id"):
			result["execution_id"]=data["execution_id"]
		if data.get("tool_slug"):
			result["tool_slug"]=data["tool_slug"]
		if data.get("query_id"):
			result["query_id"]=data["query_id"]
		if data.get("extra"):
			result.update(data["extra"])
		return result
	
	@classmethod
	def set_extra(cls, key: str, value: Any) -> None:
		"""Add an extra key-value pair to context.
		
		Args:
			key: The key name
			value: The value to store
		"""
		current=cls._get_dict()
		current.setdefault("extra", {})[key]=value
		_log_context.set(current)
	
	@classmethod
	def clear(cls) -> None:
		"""Clear all context data."""
		_log_context.set({})
	
	@classmethod
	def _get_dict(cls) -> Dict[str, Any]:
		"""Get raw context dictionary (internal copy).
		
		Returns:
			Copy of the current context dictionary
		"""
		return _log_context.get().copy()