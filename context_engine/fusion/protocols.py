"""Fusion contracts for planning, context assembly, prompting, and optimization.

Used by: recipe-owned Pre-LLM profiles, PromptBuilder
Implemented by: fusion/planning, fusion/assembly, fusion/prompt, and fusion/optimization modules
Wired in: FusionContainer
"""

from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

from langchain_core.messages import BaseMessage

__all__ = [
	"ContextNeedsDetectorProtocol",
	"ContextPlanRefinerProtocol",
	"MCPContextAssemblerProtocol",
	"MessageBuilderProtocol",
	"PromptBuilderProtocol",
	"ScopeContinuityResolverProtocol",
]


@runtime_checkable
class ContextNeedsDetectorProtocol(Protocol):
	"""Detects optional context loading needs before expensive loaders run."""

	def detect(self, request: Any) -> Any:
		"""Return per-request context loading signals."""
		...


@runtime_checkable
class ContextPlanRefinerProtocol(Protocol):
	"""Optionally refines ContextPlan after session memory is available."""

	async def refine(
		self,
		*,
		request: Any,
		plan: Any,
		conversation_summary: str = "",
		recent_messages: Optional[List[BaseMessage]] = None,
		document_filenames: Optional[List[str]] = None,
		active_focus: Optional[Any] = None,
	) -> Any:
		"""Return a refined ContextPlan with effective query metadata."""
		...


@runtime_checkable
class ScopeContinuityResolverProtocol(Protocol):
	"""Derives safe executable working scope from validated filters and session metadata."""

	def resolve(
		self,
		*,
		request: Any,
		conversation_summary: str = "",
		recent_messages: Optional[List[BaseMessage]] = None,
		session_meta: Optional[Dict[str, Any]] = None,
	) -> Any:
		"""Return a scope decision with optional active focus and scope ledger."""
		...


@runtime_checkable
class MCPContextAssemblerProtocol(Protocol):
	"""Assembles MCPContext from request, memory, and loaded resources."""

	def assemble(self, request: Any, langchain_memory: Any, business_resources: Any, tracker: Any) -> Any:
		"""Return MCPContext ready for tool execution."""
		...


@runtime_checkable
class MessageBuilderProtocol(Protocol):
	"""Builds system messages and assembles final prompt sequence."""

	def build_system_prefix(self, mcp_context: Any) -> List[BaseMessage]:
		"""Build system prefix messages with instructions and context."""
		...

	def assemble_final(
		self,
		system_prefix: List[BaseMessage],
		chat_history: List[BaseMessage],
		current_user_turn: BaseMessage,
		tool_selection_message: Optional[BaseMessage],
		tool_result_messages: List[BaseMessage],
		summary_memory: str,
		variable_context_blocks: Optional[List[str]] = None,
	) -> List[BaseMessage]:
		"""Assemble final message sequence for LLM invocation."""
		...


@runtime_checkable
class PromptBuilderProtocol(Protocol):
	"""Builds prompts for LLM invocation."""

	async def synthesize(
		self,
		mcp_context: Any,
		*,
		chat_history: List[BaseMessage],
		selection_message: Optional[Any] = None,
		tool_result_messages: List[BaseMessage],
		summary_memory: str,
		tool_metadata_by_name: Optional[Dict[str, Dict[str, Any]]] = None,
	) -> List[BaseMessage]:
		"""Build final prompt messages."""
		...
