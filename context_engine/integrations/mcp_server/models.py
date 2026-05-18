"""MCP Server integration models owned by the CE-facing adapter."""

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field, ConfigDict

__all__ = [
	"BusinessContext",
	"ExecuteResult",
	"ToolResultEnvelope",
	"ToolStageResult",
]


@dataclass
class BusinessContext:
	"""Business context used for MCP tool discovery and access filtering."""

	business_id: str
	domain: str="all"
	tier: str="free"

	def to_dict(self) -> Dict[str, str]:
		return {"business_id": self.business_id, "domain": self.domain, "tier": self.tier}


@dataclass
class ExecuteResult:
	final_response: str
	tool_calls: Optional[Any]=None
	debug_logs: Optional[List[str]]=None
	error: Optional[str]=None


class ToolResultEnvelope(BaseModel):
	"""Structured wrapper for a single MCP tool result before prompt assembly."""

	tool_name: str
	status: Literal["success", "error", "timeout", "empty"]="success"
	summary: str=Field("", description="1-2 sentence summary. Never truncated.")
	data: Any=Field(None, description="Full result payload. Truncated first when over budget.")
	citations: List[str]=Field(default_factory=list, description="Source references. Never truncated.")
	confidence: Optional[float]=Field(None, description="Result confidence if available.")
	retrieval_mode: Optional[str]=Field(None, description="vector, text, hybrid, cache")
	chunk_count: Optional[int]=Field(None, description="Number of chunks retrieved.")
	truncated: bool=Field(False, description="True if data was truncated to fit context budget.")


class ToolStageResult(BaseModel):
	selection_message: Optional[BaseMessage]
	tool_calls: List[dict]
	tool_result_messages: List[BaseMessage]
	tool_metadata_by_name: Dict[str, dict]=Field(default_factory=dict)
	debug_logs: List[str]=Field(default_factory=list)
	execution_warnings: List[dict]=Field(default_factory=list,
		description="Warnings from tool selection/execution for the tracker")

	model_config=ConfigDict(arbitrary_types_allowed=True)
