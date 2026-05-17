# context_engine/core/interfaces.py
"""
Core Protocol Interfaces for Context Engine Pipeline.

These define contracts for the MAIN PIPELINE components:
- Context loading (session memory, business resources)
- Prompt building (message assembly, context optimization)
- Persistence (session memory, business summaries)
- Observability (telemetry, tracing)

For PHASE protocols (PreLLM, LLM, PostLLM), see core/phases.py

For MCP-SPECIFIC protocols (tool loading, selection, execution),
see client/mcp/interfaces/interfaces.py - those are internal to
the MCP client and not part of the main pipeline contract.

Architecture:
┌─────────────────────────────────────────────────────────────────────┐
│  core/interfaces.py (THIS FILE)                                     │
│  Main pipeline contracts - used by phases and DI container          │
│  ├── ContextLoaderProtocol, ParallelLoaderProtocol                  │
│  ├── PromptBuilderProtocol, MessageBuilderProtocol                  │
│  ├── PersistenceCoordinatorProtocol, MemoryCompressionProtocol      │
│  ├── ToolExecutorProtocol (high-level, used by PreLLMPhase)         │
│  └── TelemetryProtocol, TracerProtocol, PostProcessorProtocol       │
├─────────────────────────────────────────────────────────────────────┤
│  client/mcp/interfaces/interfaces.py                                │
│  MCP client internal contracts - used only within MCP client        │
│  ├── ToolLoader, ToolSelector, ToolExecutor (MCP-specific)          │
│  ├── MCPTransport, LLMClient                                        │
│  └── PostProcessor, Tracer (MCP tool processing)                    │
└─────────────────────────────────────────────────────────────────────┘
"""

from typing import TYPE_CHECKING, Protocol, Dict, List, Any, Optional, Tuple, runtime_checkable, Literal

from langchain_core.messages import BaseMessage

from context_engine.models.model_selection import ModelSelectionResult

if TYPE_CHECKING:
	from context_engine.models.grounding import EvalEvent, GroundingEvaluationInput, GroundingGuardResult


# ═══════════════════════════════════════════════════════════════════════════
# CONTEXT LOADING PROTOCOLS
# ═══════════════════════════════════════════════════════════════════════════

@runtime_checkable
class ContextLoaderProtocol(Protocol):
	"""Loads session context from storage."""
	
	# Expose store for fallback memory creation
	store: Any
	language_model: Any
	
	async def load_session_context(self, *, business_id: str, session_id: str, user_id: Optional[str] = None,
								   data_type: str = "general") -> Tuple[Any, Optional[Any]]:
		"""Load session memory and context."""
		...


@runtime_checkable
class ParallelLoaderProtocol(Protocol):
	"""Loads business resources in parallel."""
	
	async def load_all(self, *, request: Any, context_needs: Optional[Any] = None) -> Any:
		"""Load all business resources."""
		...


@runtime_checkable
class ContextNeedsDetectorProtocol(Protocol):
	"""Detects optional context loading needs before expensive loaders run."""

	def detect(self, request: Any) -> Any:
		"""Return per-request context loading signals."""
		...


@runtime_checkable
class ActiveFocusResolverProtocol(Protocol):
	"""Derives the current working-memory focus from already-loaded request context."""

	def resolve(self, *, request: Any, conversation_summary: str = "",
				recent_messages: Optional[List[BaseMessage]] = None) -> Any:
		"""Return a response-safe active focus object when one can be resolved."""
		...


@runtime_checkable
class SessionMemoryStoreProtocol(Protocol):
	"""Minimal session-memory store contract needed outside concrete memory modules."""

	def load_context(self, business_id: str, session_id: str, user_id: Optional[str] = None) -> Optional[Any]:
		"""Load last known session context, or None if not found/expired."""
		...

	def save_context(self, context: Any) -> None:
		"""Persist a session context."""
		...


# ═══════════════════════════════════════════════════════════════════════════
# TOOL EXECUTION PROTOCOLS
# ═══════════════════════════════════════════════════════════════════════════

@runtime_checkable
class ContextPlanRefinerProtocol(Protocol):
	"""Optionally refines ContextPlan after session memory is available."""

	async def refine(self, *, request: Any, plan: Any, conversation_summary: str = "",
					 recent_messages: Optional[List[BaseMessage]] = None,
					 document_filenames: Optional[List[str]] = None,
					 active_focus: Optional[Any] = None) -> Any:
		"""Return a refined ContextPlan with effective query metadata."""
		...


@runtime_checkable
class ToolExecutorProtocol(Protocol):
	"""Executes MCP tools based on context."""
	
	async def run_tools_async(self, mcp_context: Any) -> Any:
		"""Execute tools and return results."""
		...


# ═══════════════════════════════════════════════════════════════════════════
# PROMPT BUILDING PROTOCOLS
# ═══════════════════════════════════════════════════════════════════════════

@runtime_checkable
class MessageBuilderProtocol(Protocol):
	"""Builds system messages and assembles final prompt sequence."""
	
	def build_system_prefix(self, mcp_context: Any) -> List[BaseMessage]:
		"""Build system prefix messages with instructions and context."""
		...
	
	def assemble_final(self, system_prefix: List[BaseMessage], chat_history: List[BaseMessage],
					   current_user_turn: BaseMessage, tool_selection_message: Optional[BaseMessage],
					   tool_result_messages: List[BaseMessage], summary_memory: str,
					   variable_context_blocks: Optional[List[str]] = None) -> List[BaseMessage]:
		"""Assemble final message sequence for LLM invocation."""
		...


@runtime_checkable
class PromptBuilderProtocol(Protocol):
	"""Builds prompts for LLM invocation."""
	
	async def synthesize(self, mcp_context: Any, *, chat_history: List[BaseMessage],
						 selection_message: Optional[Any] = None, tool_result_messages: List[BaseMessage],
						 summary_memory: str, tool_metadata_by_name: Optional[Dict[str, Dict[str, Any]]] = None,
						 ) -> List[BaseMessage]:
		"""Build final prompt messages."""
		...


# ═══════════════════════════════════════════════════════════════════════════
# KB USAGE TRACKING PROTOCOL
# ═══════════════════════════════════════════════════════════════════════════

@runtime_checkable
class KBUsageTrackerProtocol(Protocol):
	"""Tracks business-owned Knowledge Base usage after CE has used entries."""

	async def track_kb_usage(self, business_id: str, entry_ids: List[str]) -> None:
		"""
		Record post-LLM usage for KB entries owned by the given business.

		Implementations should be fire-and-forget safe — failures must be
		logged and swallowed, never propagated to the caller.
		"""
		...

@runtime_checkable
class PostTurnHookProtocol(Protocol):
	"""Receives bounded post-turn events such as completed turns or served cache hits."""

	async def handle(self, *, event_name: str, payload: Dict[str, Any]) -> None:
		"""Handle a post-turn event. Implementations must fail open."""
		...


@runtime_checkable
class ModelSelectorProtocol(Protocol):
	"""Selects the synthesis model and timeout for a request policy."""

	def select(self, policy: Optional[Any] = None) -> ModelSelectionResult:
		"""Return the model selection for this request."""
		...


@runtime_checkable
class AnswerGroundingGuardProtocol(Protocol):
	"""Evaluates the final answer against already-available grounding evidence."""

	async def evaluate(self, evaluation_input: "GroundingEvaluationInput") -> "GroundingGuardResult":
		"""Return the deterministic grounding decision for a response."""
		...


@runtime_checkable
class GroundingModeDeriverProtocol(Protocol):
	"""Derives the request grounding mode from existing CE signals."""

	def derive(self, request: Any, context_strategy: Any = None, mcp_context: Any = None) -> Any:
		"""Return a GroundingMode-compatible value."""
		...


@runtime_checkable
class GroundingEvidenceExtractorProtocol(Protocol):
	"""Extracts a reusable evidence snapshot from tool messages or cached results."""

	def extract(
		self,
		tool_messages: Optional[Any] = None,
		tool_stage_summary: Optional[Dict[str, Any]] = None,
		request_filters: Optional[Dict[str, Any]] = None,
	) -> Any:
		"""Return a GroundingEvidenceSnapshot-compatible value."""
		...


@runtime_checkable
class EvalEventStoreProtocol(Protocol):
	"""Stores versioned evaluation events outside the response path."""

	async def write_event(self, event: "EvalEvent") -> bool:
		"""Persist an eval event. Implementations must fail open."""
		...


# ═══════════════════════════════════════════════════════════════════════════
# PERSISTENCE PROTOCOLS
# ═══════════════════════════════════════════════════════════════════════════

@runtime_checkable
class PersistenceCoordinatorProtocol(Protocol):
	"""Coordinates persistence of session and business data."""
	
	async def persist_turn_async(self, *, business_id: str, session_id: str, user_id: Optional[str] = None,
								 user_query: str, ai_response: str, langchain_memory: Any, mcp_context: Any,
								 session_context: Optional[Any] = None,
								 mode: Literal["full", "essential"] = "full", ) -> Dict[str, Any]:
		"""Persist turn data to storage."""
		...


@runtime_checkable
class MemoryCompressionProtocol(Protocol):
	"""Compresses conversation history to fit token budgets."""
	
	def compress_and_rollup(self, *, messages: List[BaseMessage], prior_summary: str, keep_recent: int,
							max_token_limit: int) -> Dict[str, Any]:
		"""
		Compress older messages and generate updated summary.
		
		Returns:
			Dict with keys: summary, retained_messages, compression_applied, rollup_applied
		"""
		...


# ═══════════════════════════════════════════════════════════════════════════
# OBSERVABILITY PROTOCOLS
# ═══════════════════════════════════════════════════════════════════════════

@runtime_checkable
class TelemetryProtocol(Protocol):
	"""Telemetry and observability."""
	
	def track_request(self, request: Any, trace_id: Optional[str] = None) -> Any:
		"""Track request lifecycle."""
		...


@runtime_checkable
class TracerProtocol(Protocol):
	"""Tracing for tool execution and LLM calls."""
	
	def start(self, name: str, **kwargs) -> Any:
		"""Start a trace span."""
		...
	
	def update(self, **kwargs) -> None:
		"""Update current trace with data."""
		...
	
	def flush(self) -> None:
		"""Flush trace data."""
		...


# ═══════════════════════════════════════════════════════════════════════════
# POST-PROCESSING PROTOCOLS
# ═══════════════════════════════════════════════════════════════════════════

@runtime_checkable
class PostProcessorProtocol(Protocol):
	"""Post-processes tool result messages."""
	
	def process_tool_messages(self, messages: List[BaseMessage]) -> List[BaseMessage]:
		"""Process and transform tool result messages."""
		...



# ═══════════════════════════════════════════════════════════════════════════
# CACHE EVALUATION PROTOCOLS
# ═══════════════════════════════════════════════════════════════════════════

@runtime_checkable
class SimilarityEvaluatorProtocol(Protocol):
	"""
	Reusable semantic similarity evaluation for any cache layer.

	Used by Layer 1 (tool result cache), Tier 2 (session cache), and any
	future cache layer that needs semantic matching.

	Implementations must be stateless and thread-safe (DI singleton).
	"""

	def embed(self, text: str) -> List[float]:
		"""Compute normalized embedding for a text."""
		...

	def similarity(self, embedding_a: List[float], embedding_b: List[float]) -> float:
		"""Cosine similarity between two normalized embeddings."""
		...

	def is_match(self, query_embedding: List[float], candidate_embedding: List[float],
				 threshold: Optional[float] = None) -> Tuple[bool, float]:
		"""Evaluate if two embeddings match above threshold. Returns (match, score)."""
		...

	def find_best_match(self, query_embedding: List[float],
						candidates: List[List[float]],
						threshold: Optional[float] = None) -> Optional[Any]:
		"""Find the best matching candidate above threshold."""
		...

	def find_all_matches(self, query_embedding: List[float],
						 candidates: List[List[float]],
						 threshold: Optional[float] = None) -> List[Any]:
		"""Find all matching candidates above threshold, sorted by score descending."""
		...
