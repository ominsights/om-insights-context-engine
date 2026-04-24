# context_engine/client/mcp/models.py
from dataclasses import dataclass
from typing import Any
from typing import Dict, List, Optional

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field


@dataclass
class ExecuteResult:
	final_response: str
	tool_calls: Optional[Any]=None
	debug_logs: Optional[List[str]]=None
	error: Optional[str]=None


class ToolStageResult(BaseModel):
	selection_message: Optional[BaseMessage]
	tool_calls: List[dict]
	tool_result_messages: List[BaseMessage]
	tool_metadata_by_name: Dict[str, dict]=Field(default_factory=dict)
	debug_logs: List[str]=Field(default_factory=list)
	execution_warnings: List[dict]=Field(default_factory=list,
		description="Warnings from tool selection/execution for the tracker")

	class Config:
		arbitrary_types_allowed=True  # needed because BaseMessage isn't a pydantic model
