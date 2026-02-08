# context_engine/memory/compression_strategy.py
"""
Memory Compression Strategy - Handles compression and rollup of conversation history.

Extracted from PersistenceCoordinator to follow Single Responsibility Principle.
Implements MemoryCompressionProtocol from core/interfaces.py.
"""

from dataclasses import dataclass
from typing import List, Dict, Any

from langchain.memory import ConversationSummaryBufferMemory
from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

from context_engine.core.interfaces import MemoryCompressionProtocol
from context_engine.memory.intelligent_compressor import IntelligentMemoryCompressor
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine")


@dataclass
class CompressionResult:
    """Result of compression/rollup operation."""
    summary: str
    retained_messages: List[BaseMessage]
    compression_applied: bool
    rollup_applied: bool
    summary_updated: bool
    timings: Dict[str, float]


class DefaultCompressionStrategy(MemoryCompressionProtocol):
    """
    Default implementation of memory compression strategy.
    
    Handles:
    - Token budget monitoring
    - Unified compress+rollup (single LLM call)
    - Rolling summary updates
    
    OPTIMIZED FLOW (max 1 LLM call per turn):
    ┌─────────────────────────────────────────────────────────────────────┐
    │ Check triggers:                                                     │
    │    ├─ Token budget > threshold → Unified Compress+Rollup (LLM call) │
    │    ├─ Turn count >= N         → Unified Compress+Rollup (LLM call)  │
    │    └─ Turn count % 5 == 0     → Rolling Summary only (LLM call)     │
    └─────────────────────────────────────────────────────────────────────┘
    
    Key optimization: Compression and Rollup are merged into ONE operation
    since both do the same thing (summarize older messages).
    """

    def __init__(self, language_model: BaseLanguageModel, *, max_token_limit: int = 1600,
            compression_threshold: float = 0.8, compression_target: float = 0.6, compression_keep_recent: int = 3,
            rollup_every_n_turns: int = 10, keep_last_messages: int = 4, ):
        """
        Initialize compression strategy.
        
        Args:
            language_model: LLM for generating summaries
            max_token_limit: Maximum tokens for buffer memory
            compression_threshold: Token budget threshold to trigger compression (0.8 = 80%)
            compression_target: Target compression ratio (0.6 = 40% reduction)
            compression_keep_recent: Messages to keep in full during compression
            rollup_every_n_turns: Turns before triggering rollup
            keep_last_messages: Messages to keep after rollup
        """
        self.language_model = language_model
        self.max_token_limit = max_token_limit
        self.compression_threshold = compression_threshold
        self.compression_keep_recent = compression_keep_recent
        self.rollup_every_n_turns = rollup_every_n_turns
        self.keep_last_messages = keep_last_messages

        # Initialize intelligent compressor
        self.compressor = IntelligentMemoryCompressor(llm=language_model, compression_target=compression_target)

    def compress_and_rollup(self, *, messages: List[BaseMessage], prior_summary: str, keep_recent: int,
            max_token_limit: int, ) -> Dict[str, Any]:
        """
        Compress older messages and generate updated summary.
        
        Protocol method implementation.
        
        Args:
            messages: Current conversation messages
            prior_summary: Existing rolling summary
            keep_recent: Number of recent messages to keep
            max_token_limit: Token budget limit
            
        Returns:
            Dict with: summary, retained_messages, compression_applied, rollup_applied
        """
        import time
        timings = {}
        start = time.time()

        if not messages or len(messages) <= keep_recent:
            return {"summary": prior_summary, "retained_messages": messages, "compression_applied": False,
                "rollup_applied": False, "summary_updated": False, "timings": {"compress_rollup_ms": 0.0}}

        # Determine cutoff
        cutoff_index = max(0, len(messages) - keep_recent)
        older_messages = messages[:cutoff_index]
        retained_messages = messages[cutoff_index:]

        if not older_messages:
            return {"summary": prior_summary, "retained_messages": retained_messages, "compression_applied": False,
                "rollup_applied": False, "summary_updated": False, "timings": {"compress_rollup_ms": 0.0}}

        # Single LLM call to summarize older messages
        temporary_memory = ConversationSummaryBufferMemory(llm=self.language_model, return_messages=True)
        new_summary = temporary_memory.predict_new_summary(older_messages, prior_summary)

        timings["compress_rollup_ms"] = (time.time() - start) * 1000

        return {"summary": new_summary, "retained_messages": retained_messages, "compression_applied": True,
            "rollup_applied": True, "summary_updated": True, "timings": timings}

    def should_compress(self, messages: List[BaseMessage], turn_count: int) -> tuple[bool, str]:
        """
        Determine if compression/rollup is needed.
        
        Args:
            messages: Current conversation messages
            turn_count: Current turn count in session
            
        Returns:
            Tuple of (should_compress, reason)
        """
        # Check token budget
        if len(messages) > self.compression_keep_recent:
            current_token_count = self.compressor._count_message_tokens(messages)
            token_budget_threshold = int(self.max_token_limit * self.compression_threshold)

            if current_token_count >= token_budget_threshold:
                return True, "token_budget_exceeded"

        # Check turn threshold
        if turn_count >= self.rollup_every_n_turns:
            return True, "turn_threshold_reached"

        return False, "no_compression_needed"

    def generate_rolling_summary(self, user_text: str, ai_text: str, prior_summary: str) -> str:
        """
        Generate incremental rolling summary for current turn.
        
        Used when full compression isn't needed but we want to update
        the summary periodically (every 5 turns).
        
        Args:
            user_text: User's message this turn
            ai_text: AI's response this turn
            prior_summary: Existing rolling summary
            
        Returns:
            Updated rolling summary
        """
        delta_messages: List[BaseMessage] = []
        if user_text:
            delta_messages.append(HumanMessage(content=user_text))
        if ai_text:
            delta_messages.append(AIMessage(content=ai_text))

        if not delta_messages:
            return prior_summary

        temporary_memory = ConversationSummaryBufferMemory(llm=self.language_model, return_messages=True)
        return temporary_memory.predict_new_summary(delta_messages, prior_summary)
