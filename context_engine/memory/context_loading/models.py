"""Models for memory context-loading operations."""
from typing import Optional, Dict, List, Any

from pydantic import BaseModel, Field, ConfigDict

__all__ = ["ParallelLoadResult"]


class ParallelLoadResult(BaseModel):
	"""
	Result of parallel context loading.
	
	Contains loaded context sources along with timing and error information
	for observability and debugging.
	"""
	cross_session_memory: Optional[Dict[str, Any]]=Field(
		None,
		description="Loaded cross-session context derived from other session checkpoints",
	)
	kb_entries: List[Dict[str, Any]]=Field(default_factory=list,
										   description="Loaded Knowledge Base entries resolved for the current context")
	load_times: Dict[str, float]=Field(default_factory=dict, description="Load time in seconds for each source")
	errors: List[str]=Field(default_factory=list, description="Errors encountered during loading")
	
	model_config=ConfigDict(arbitrary_types_allowed=True)
