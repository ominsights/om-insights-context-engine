"""Tool-cache models owned by the cache/tool layer."""

from datetime import datetime
from typing import Any, Dict

from pydantic import BaseModel

__all__ = ["ToolCacheEntry"]


class ToolCacheEntry(BaseModel):
	"""Entry in MCP tool result cache."""
	
	tool_name: str
	tool_args: Dict[str, Any]
	result: Any
	timestamp: datetime
	ttl: int
	hit_count: int=0
