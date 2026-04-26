# context_engine/models/context_loading.py
"""
Models for context loading operations.
"""
from typing import Optional, Dict, List, Any

from pydantic import BaseModel, Field, ConfigDict


class ParallelLoadResult(BaseModel):
	"""
	Result of parallel context loading.
	
	Contains loaded business data along with timing and error information
	for observability and debugging.
	"""
	business_summary: Optional[Dict[str, Any]]=Field(None,
													 description="Loaded business summaries (session-level or business-level)")
	kb_entries: List[Dict[str, Any]]=Field(default_factory=list,
										   description="Loaded Knowledge Base entries resolved for the current context")
	load_times: Dict[str, float]=Field(default_factory=dict, description="Load time in seconds for each source")
	errors: List[str]=Field(default_factory=list, description="Errors encountered during loading")
	
	model_config=ConfigDict(arbitrary_types_allowed=True)
