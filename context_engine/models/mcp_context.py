from typing import List, Optional, Dict, Any

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field, ConfigDict

from context_engine.models.execution_policy import ExecutionPolicy
from context_engine.models.context_strategy import ContextStrategyTrace
from context_engine.evidence.models import EvidencePlan
from context_engine.models.request import Request
from shared_layer.model.kb_contracts import ResolvedKBContext


class MCPContext(BaseModel):
	"""
	Unified context model for Context Engine request processing and MCP tool orchestration.
	
	This model serves as the central data structure that flows through the entire request lifecycle,
	accumulating state, memory, tool results, and processing artifacts.
	
	The context model is designed to be mutable and grows throughout request processing:
	1. Initialized with request and session information
	2. Populated with session history and long-term memory
	3. Enhanced with resources and active tools
	4. Updated with tool execution results
	5. Enriched with LLM-generated response
	6. Finalized with debug logs and metadata
	
	Attributes:
		request: The original incoming request containing query and metadata
		session_id: Unique identifier for the conversation session
		conversation_id: Optional identifier for the specific conversation thread
		history: Provider-safe previous conversational messages for tool selection
		memory: Dictionary containing request memory such as cross-session context
		summary_memory: Rolling conversation summary for efficient prompt construction
		resources: List of domain-specific resources and context data
		active_tools: List of MCP tool names available for execution
		response: Final generated response from the LLM
		response_mode: Format mode for the response (text, summary, tabular, chart, raw_json)
		debug_logs: List of debug messages collected during request processing
	
	Note:
		This model allows arbitrary types (like LangChain messages) to support integration
		with the LangChain framework and other external libraries.
	"""
	
	# Request and Session Info
	request: Request=Field(..., description="The original incoming request containing query, filters, and metadata")
	session_id: Optional[str]=Field(None, description="Optional identifier for the conversation session")
	conversation_id: Optional[str]=Field(None,
										 description="Optional identifier for the specific conversation thread within a session")
	
	# Memory and Prompt History
	history: List[BaseMessage]=Field(default_factory=list,
									 description="Provider-safe previous conversational messages for tool selection")
	memory: Dict[str, Any]=Field(default_factory=dict,
								 description="Dictionary containing long-term memory such as AI-generated summaries and business context")
	summary_memory: str=Field(default="",
							  description="Compressed/pruned version of memory for efficient prompt construction")
	
	# Resources and Agent Planning
	resources: List[Dict[str, Any]]=Field(default_factory=list,
										  description="List of domain-specific resources and context data attached to the request")
	kb_context: Optional[ResolvedKBContext]=Field(default=None,
												  description="The strictly typed Policy/Template runtime contract passed to Tools/LLMs")
	active_tools: List[str]=Field(default_factory=list,
								  description="List of MCP tool names that are available for execution in this context")
	tool_results: List[BaseMessage]=Field(default_factory=list,
										  description="Tool result messages produced during Pre-LLM execution")
	tool_metadata_by_name: Dict[str, Dict[str, Any]]=Field(default_factory=dict,
														   description="MCP tool metadata keyed by tool name for downstream policy and grounding decisions")
	
	# Execution governance
	policy: ExecutionPolicy=Field(default_factory=ExecutionPolicy,
								  description="Execution policy governing tool selection, caching, and output behavior")
	context_strategy: Optional[ContextStrategyTrace]=Field(default=None,
														   description="Response-safe strategy trace for context planning and execution")
	grounding_guard_result: Optional[Dict[str, Any]]=Field(
		default=None,
		description="Internal full grounding guard result for cache/eval sinks; public response uses context_strategy.actual",
	)
	evidence_plan: Optional[EvidencePlan]=Field(default=None, description="CE-owned evidence graph planned before MCP provider execution")
	
	# Final output
	response: Optional[str]=Field(None, description="Final generated response from the LLM")
	response_mode: Optional[str]=Field("auto",
									   description="Format mode for the response (auto, summary, tabular, detailed, raw_json)")
	
	# For debug + logs
	debug_logs: List[str]=Field(default_factory=list,
								description="List of debug messages collected during request processing for troubleshooting")
	
	model_config=ConfigDict(arbitrary_types_allowed=True)
