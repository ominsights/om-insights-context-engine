# context_engine/core/phases.py
"""
Phase protocols for Context Engine pipeline.

These define contracts for the three main processing phases:
1. Pre-LLM: Context loading, assembly, tool execution, prompt building
2. LLM: Language model invocation
3. Post-LLM: Persistence and cleanup

Each phase is injectable, allowing for easy extension and testing.
"""

from typing import Protocol, List, Any, Optional, runtime_checkable

from langchain_core.messages import BaseMessage


@runtime_checkable
class PreLLMPhaseProtocol(Protocol):
	"""
	Contract for pre-LLM processing phase.
	
	Responsible for:
	- Loading session context and business resources
	- Assembling MCP context
	- Executing MCP tools
	- Building final prompt messages
	
	Implementations can be swapped to add RAG, caching, or custom logic.
	"""
	
	async def execute(self, request: Any, tracker: Any) -> "PreLLMResult":
		"""
		Execute pre-LLM phase.
		
		Args:
			request: The incoming Request object
			tracker: Telemetry tracker for observability
			
		Returns:
			PreLLMResult containing messages, context, memory, and debug logs
		"""
		...


@runtime_checkable
class LLMPhaseProtocol(Protocol):
	"""
	Contract for LLM invocation phase.
	
	Responsible for:
	- Invoking the language model with prepared messages
	- Handling timeouts and retries
	- Extracting response and token usage
	
	Implementations can swap LLM providers (OpenAI, Anthropic, Azure, etc.)
	"""
	
	async def execute(self, messages: List[BaseMessage], context: Any, tracker: Any) -> "LLMResult":
		"""
		Execute LLM phase.
		
		Args:
			messages: Final prompt messages for LLM
			context: MCPContext for configuration access
			tracker: Telemetry tracker for observability
			
		Returns:
			LLMResult containing response text and token usage
		"""
		...


@runtime_checkable
class PostLLMPhaseProtocol(Protocol):
	"""
	Contract for post-LLM processing phase.
	
	Responsible for:
	- Persisting session memory
	- Updating rolling summaries
	- Storing business summaries (periodic)
	
	Runs asynchronously (non-blocking) after response is returned.
	"""
	
	async def execute(self, request: Any, llm_result: "LLMResult", pre_llm_result: "PreLLMResult",
					  tracker: Any) -> None:
		"""
		Execute post-LLM phase.
		
		Args:
			request: The original Request object
			llm_result: Result from LLM phase
			pre_llm_result: Result from pre-LLM phase
			tracker: Telemetry tracker for observability
		"""
		...


# ═══════════════════════════════════════════════════════════════════════════
# PRE-LLM SUB-COMPONENT PROTOCOLS
# ═══════════════════════════════════════════════════════════════════════════

@runtime_checkable
class KBRefinementPhaseProtocol(Protocol):
	"""
	Contract for KB refinement phase (Pass 2 of two-pass architecture).
	
	Responsible for:
	- Checking if refinement is needed (templates/exemplars present)
	- Reformatting Pass 1 output using KB templates
	- Graceful degradation (returns original on failure)
	
	Implementations can swap refinement strategies without changing the orchestrator.
	"""
	
	def should_refine(self, kb_context: Any, response_text: str, response_mode: str = "auto") -> bool:
		"""Check if KB refinement should run."""
		...
	
	async def execute(self, original_response: str, kb_context: Any, tracker: Any,
					  response_mode: str = "auto", evidence_messages: Optional[List[Any]] = None,
					  prior_token_usage: Optional[dict] = None) -> "LLMResult":
		"""
		Execute KB refinement (Pass 2).
		
		Args:
			original_response: Pass 1 LLM output
			kb_context: ResolvedKBContext with templates/exemplars
			tracker: Telemetry tracker
			response_mode: Requested response mode contract from the original request
			evidence_messages: Optional bounded tool evidence carried forward from Pass 1
			prior_token_usage: Pass 1 token usage for combined accounting
			
		Returns:
			LLMResult with refined response (or original on failure)
		"""
		...


@runtime_checkable
class MCPContextAssemblerProtocol(Protocol):
	"""
	Contract for MCP context assembly.
	
	Assembles the MCPContext from request, memory, and resources.
	Injectable to customize context structure for different use cases.
	"""
	
	def assemble(self, request: Any, langchain_memory: Any, business_resources: Any, tracker: Any) -> Any:
		"""
		Assemble MCP context from components.
		
		Args:
			request: The incoming Request object
			langchain_memory: Loaded LangChain memory
			business_resources: Loaded business resources
			tracker: Telemetry tracker
			
		Returns:
			MCPContext ready for tool execution
		"""
		...


# Import result types for type hints (defined in models/phase_results.py)
# Using forward references to avoid circular imports
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from context_engine.models.phase_results import PreLLMResult, LLMResult
