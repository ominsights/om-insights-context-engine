"""
Smart Context Window Manager for intelligent context selection and optimization.

This module provides the SmartContextManager class that optimizes context
to fit within token budgets while maximizing relevance to the current query.
"""

from typing import List, Optional, Dict, Any, Tuple, Callable
from dataclasses import dataclass
import logging

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
import tiktoken

logger = logging.getLogger(__name__)


@dataclass
class OptimizedContext:
    """
    Result of context optimization containing selected elements within token budget.
    
    Attributes:
        selected_messages: Messages selected for inclusion in the prompt
        selected_summaries: Summary text selected for inclusion (if any)
        selected_tool_results: Tool result messages selected for inclusion
        selected_resources: Resources selected for inclusion
        total_tokens: Total token count of selected context
        ranking_scores: Relevance scores for each selected element
    """
    selected_messages: List[BaseMessage]
    selected_summaries: Optional[str]
    selected_tool_results: List[BaseMessage]
    selected_resources: List[Dict[str, Any]]
    total_tokens: int
    ranking_scores: Dict[str, float]


class SmartContextManager:
    """
    Manages context window by ranking and selecting most relevant content.
    
    This manager implements intelligent context selection to fit within token budgets
    while maximizing relevance to the current query. It uses a reranker for relevance
    scoring and implements prioritization rules:
    1. Recent messages (always included if possible)
    2. Relevant historical messages (ranked by reranker)
    3. Tool results (truncated if needed)
    4. Summaries (included if space permits)
    5. Resources (included if space permits)
    
    The manager ensures the token budget is never exceeded while including
    the most valuable context for generating accurate responses.
    """
    
    def __init__(
        self,
        reranker: Optional[Any] = None,
        token_counter: Optional[Callable[[str], int]] = None,
        max_tokens: int = 4000,
        encoding_name: str = "cl100k_base",
        recent_message_count: int = 3
    ):
        """
        Initialize the Smart Context Manager.
        
        Args:
            reranker: Optional reranker for relevance scoring (if None, uses recency)
            token_counter: Optional custom token counting function
            max_tokens: Maximum tokens allowed in optimized context
            encoding_name: Tiktoken encoding name for token counting
            recent_message_count: Number of recent messages to always preserve
        """
        self.reranker = reranker
        self.max_tokens = max_tokens
        self.recent_message_count = recent_message_count
        
        # Initialize tiktoken encoder
        try:
            self.encoder = tiktoken.get_encoding(encoding_name)
        except Exception:
            # Fallback to a common encoding if specified one fails
            self.encoder = tiktoken.get_encoding("cl100k_base")
        
        # Use custom token counter if provided, otherwise use tiktoken
        if token_counter:
            self.token_counter = token_counter
        else:
            self.token_counter = self._count_tokens_tiktoken
    
    def _count_tokens_tiktoken(self, text: str) -> int:
        """
        Count tokens using tiktoken encoder.
        
        Args:
            text: Text to count tokens for
            
        Returns:
            Number of tokens in the text
        """
        if not text:
            return 0
        return len(self.encoder.encode(text))
    
    def _count_message_tokens(self, message: BaseMessage) -> int:
        """
        Count tokens in a message including role overhead.
        
        Args:
            message: Message to count tokens for
            
        Returns:
            Number of tokens including message formatting overhead
        """
        # Count content tokens
        content_tokens = self.token_counter(str(message.content))
        
        # Add overhead for message formatting (role, formatting tokens)
        # Typical overhead is ~4 tokens per message for role and formatting
        overhead = 4
        
        return content_tokens + overhead
    
    async def optimize_context(
        self,
        query: str,
        chat_history: List[BaseMessage],
        summaries: Optional[str],
        tool_results: List[BaseMessage],
        resources: List[Dict[str, Any]]
    ) -> OptimizedContext:
        """
        Rank and select context elements to fit token budget.
        
        Implements prioritization strategy:
        1. Always include recent messages (up to recent_message_count)
        2. Rank and include relevant historical messages
        3. Include tool results (truncate if needed)
        4. Include summaries if space permits
        5. Include resources if space permits
        
        Args:
            query: Current user query for relevance ranking
            chat_history: List of previous conversation messages
            summaries: Optional summary text from long-term memory
            tool_results: List of tool execution result messages
            resources: List of resource dictionaries
            
        Returns:
            OptimizedContext with selected elements within token budget
        """
        # Track token usage
        used_tokens = 0
        ranking_scores = {}
        
        # Count query tokens (always included) with message overhead
        query_tokens = self.token_counter(query) + 4  # Add overhead for message formatting
        used_tokens += query_tokens
        
        # Step 1: Always preserve recent messages
        recent_messages = chat_history[-self.recent_message_count:] if len(chat_history) > self.recent_message_count else chat_history
        older_messages = chat_history[:-self.recent_message_count] if len(chat_history) > self.recent_message_count else []
        
        selected_messages = []
        for msg in recent_messages:
            msg_tokens = self._count_message_tokens(msg)
            if used_tokens + msg_tokens <= self.max_tokens:
                selected_messages.append(msg)
                used_tokens += msg_tokens
                ranking_scores[f"recent_msg_{len(selected_messages)}"] = 1.0
            else:
                logger.warning(f"Cannot fit all recent messages within budget. Used: {used_tokens}, Needed: {msg_tokens}")
                break
        
        # Step 2: Rank and select relevant historical messages
        if older_messages and used_tokens < self.max_tokens:
            ranked_older = self._rank_messages(query, older_messages)
            
            for msg, score in ranked_older:
                msg_tokens = self._count_message_tokens(msg)
                if used_tokens + msg_tokens <= self.max_tokens:
                    # Insert at beginning to maintain chronological order
                    selected_messages.insert(0, msg)
                    used_tokens += msg_tokens
                    ranking_scores[f"historical_msg_{len(selected_messages)}"] = score
                else:
                    break
        
        # Step 3: Include tool results (truncate if needed)
        selected_tool_results = []
        if tool_results and used_tokens < self.max_tokens:
            available_tokens = self.max_tokens - used_tokens
            selected_tool_results = self._truncate_tool_results(
                tool_results,
                available_tokens
            )
            # Count actual tokens used by selected tool results
            tool_results_tokens = sum(self._count_message_tokens(result) for result in selected_tool_results)
            # Ensure we don't exceed budget (safety check)
            if used_tokens + tool_results_tokens <= self.max_tokens:
                used_tokens += tool_results_tokens
                for i in range(len(selected_tool_results)):
                    ranking_scores[f"tool_result_{i+1}"] = 0.9
            else:
                # If truncation wasn't perfect, remove tool results
                logger.warning(f"Tool results truncation exceeded budget, skipping tool results")
                selected_tool_results = []
        
        # Step 4: Include summaries if space permits
        selected_summaries = None
        if summaries and used_tokens < self.max_tokens:
            summary_tokens = self.token_counter(summaries)
            if used_tokens + summary_tokens <= self.max_tokens:
                selected_summaries = summaries
                used_tokens += summary_tokens
                ranking_scores["summaries"] = 0.7
            else:
                # Truncate summary to fit
                available_tokens = self.max_tokens - used_tokens
                if available_tokens > 100:  # Only include if we have meaningful space
                    truncated_summary = self._truncate_text(summaries, available_tokens)
                    truncated_tokens = self.token_counter(truncated_summary)
                    # Double-check we don't exceed budget after truncation
                    if used_tokens + truncated_tokens <= self.max_tokens:
                        selected_summaries = truncated_summary
                        used_tokens += truncated_tokens
                        ranking_scores["summaries_truncated"] = 0.6
        
        # Step 5: Include resources if space permits
        selected_resources = []
        if resources and used_tokens < self.max_tokens:
            for resource in resources:
                resource_text = str(resource.get("content", ""))
                # Add overhead for resource formatting (similar to messages)
                resource_tokens = self.token_counter(resource_text) + 2
                
                if used_tokens + resource_tokens <= self.max_tokens:
                    selected_resources.append(resource)
                    used_tokens += resource_tokens
                    ranking_scores[f"resource_{len(selected_resources)}"] = 0.5
                else:
                    break
        
        logger.info(f"Context optimization complete. Used {used_tokens}/{self.max_tokens} tokens")
        
        return OptimizedContext(
            selected_messages=selected_messages,
            selected_summaries=selected_summaries,
            selected_tool_results=selected_tool_results,
            selected_resources=selected_resources,
            total_tokens=used_tokens,
            ranking_scores=ranking_scores
        )
    
    def _rank_messages(
        self,
        query: str,
        messages: List[BaseMessage]
    ) -> List[Tuple[BaseMessage, float]]:
        """
        Rank messages by relevance to current query.
        
        If a reranker is available, uses it for semantic relevance scoring.
        Otherwise, uses recency as a proxy for relevance (newer = more relevant).
        
        Args:
            query: Current user query
            messages: List of messages to rank
            
        Returns:
            List of (message, score) tuples sorted by relevance (highest first)
        """
        if not messages:
            return []
        
        if self.reranker:
            # Use reranker for semantic relevance
            try:
                # Convert messages to text for reranking
                message_texts = [str(msg.content) for msg in messages]
                scores = self.reranker.rerank(query, message_texts)
                
                # Combine messages with scores
                ranked = list(zip(messages, scores))
                ranked.sort(key=lambda x: x[1], reverse=True)
                return ranked
            except Exception as e:
                logger.warning(f"Reranker failed, falling back to recency: {e}")
        
        # Fallback: Use recency as relevance proxy
        # More recent messages get higher scores
        ranked = []
        for i, msg in enumerate(messages):
            # Score from 0.5 to 1.0 based on position (newer = higher)
            score = 0.5 + (0.5 * (i / len(messages)))
            ranked.append((msg, score))
        
        return ranked
    
    def _truncate_tool_results(
        self,
        tool_results: List[BaseMessage],
        max_tokens: int
    ) -> List[BaseMessage]:
        """
        Truncate or summarize large tool results to fit token budget.
        
        Strategy:
        1. Include all results if they fit
        2. If not, truncate individual results proportionally
        3. Preserve structure and key information
        
        Args:
            tool_results: List of tool result messages
            max_tokens: Maximum tokens available for tool results
            
        Returns:
            List of tool result messages that fit within budget
        """
        if not tool_results:
            return []
        
        # Calculate total tokens needed
        total_tokens = sum(self._count_message_tokens(msg) for msg in tool_results)
        
        # If all results fit, return them as-is
        if total_tokens <= max_tokens:
            return tool_results
        
        # Otherwise, truncate proportionally
        truncated_results = []
        tokens_per_result = max_tokens // len(tool_results)
        
        for result in tool_results:
            result_tokens = self._count_message_tokens(result)
            
            if result_tokens <= tokens_per_result:
                # Result fits, include as-is
                truncated_results.append(result)
            else:
                # Truncate result content
                truncated_content = self._truncate_text(
                    str(result.content),
                    tokens_per_result
                )
                
                # Create new message with truncated content
                if isinstance(result, HumanMessage):
                    truncated_msg = HumanMessage(content=truncated_content)
                elif isinstance(result, AIMessage):
                    truncated_msg = AIMessage(content=truncated_content)
                else:
                    truncated_msg = SystemMessage(content=truncated_content)
                
                truncated_results.append(truncated_msg)
        
        return truncated_results
    
    def _truncate_text(self, text: str, max_tokens: int) -> str:
        """
        Truncate text to fit within token budget.
        
        Adds ellipsis to indicate truncation.
        
        Args:
            text: Text to truncate
            max_tokens: Maximum tokens allowed
            
        Returns:
            Truncated text with ellipsis if needed
        """
        if not text:
            return ""
        
        # Encode and truncate
        tokens = self.encoder.encode(text)
        
        if len(tokens) <= max_tokens:
            return text
        
        # Truncate tokens and decode
        # Reserve 3 tokens for ellipsis
        truncated_tokens = tokens[:max_tokens - 3]
        truncated_text = self.encoder.decode(truncated_tokens)
        
        return truncated_text + "..."
