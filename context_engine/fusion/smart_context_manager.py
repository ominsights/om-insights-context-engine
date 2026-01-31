"""
Smart Context Window Manager for intelligent context selection and optimization.

This module provides the SmartContextManager class that optimizes context
to fit within token budgets while maximizing relevance to the current query.
"""

from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Tuple, Callable

from shared_layer.logging import StructuredLogger

import tiktoken
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage

logger = StructuredLogger.get_logger("context-manager")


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
        budget_utilization: Percentage of token budget used (0.0 to 1.0)
        dropped_elements: Count of elements dropped due to budget constraints
    """
    selected_messages: List[BaseMessage]
    selected_summaries: Optional[str]
    selected_tool_results: List[BaseMessage]
    selected_resources: List[Dict[str, Any]]
    total_tokens: int
    ranking_scores: Dict[str, float]
    budget_utilization: float = 0.0
    dropped_elements: Dict[str, int] = None

    def __post_init__(self):
        """Initialize dropped_elements if not provided."""
        if self.dropped_elements is None:
            self.dropped_elements = {}

    def get_metrics(self) -> Dict[str, Any]:
        """
        Get optimization metrics for monitoring and debugging.
        
        Returns:
            Dictionary containing optimization metrics including token usage,
            budget utilization, and counts of dropped elements.
        """
        return {"total_tokens": self.total_tokens, "budget_utilization": self.budget_utilization,
            "budget_utilization_pct": f"{self.budget_utilization * 100:.1f}%",
            "dropped_messages": self.dropped_elements.get("messages", 0),
            "dropped_tool_results": self.dropped_elements.get("tool_results", 0),
            "dropped_resources": self.dropped_elements.get("resources", 0),
            "summary_truncated": self.dropped_elements.get("summary_truncated", False),
            "selected_message_count": len(self.selected_messages),
            "selected_tool_result_count": len(self.selected_tool_results),
            "selected_resource_count": len(self.selected_resources), }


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

    def __init__(self, reranker: Optional[Any] = None, token_counter: Optional[Callable[[str], int]] = None,
                 max_tokens: int = 4000, encoding_name: str = "cl100k_base", recent_message_count: int = 3):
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

        # Token count cache for performance optimization
        self._token_cache: Dict[str, int] = {}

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
        Count tokens in a message including role overhead with caching.
        
        Uses a cache to avoid recounting tokens for the same message content.
        Different message types have different overhead costs.
        
        Args:
            message: Message to count tokens for
            
        Returns:
            Number of tokens including message formatting overhead
        """
        # Create cache key from message content and type
        content_str = str(message.content)
        message_type = message.__class__.__name__
        cache_key = f"{message_type}:{hash(content_str)}"

        # Check cache first
        if cache_key in self._token_cache:
            return self._token_cache[cache_key]

        # Count content tokens
        content_tokens = self.token_counter(content_str)

        # More accurate overhead based on message type
        # Different message types have different formatting overhead
        overhead_map = {"SystemMessage": 4, "HumanMessage": 4, "AIMessage": 4, "FunctionMessage": 7,
            # Function calls have more overhead
            "ToolMessage": 7,  # Tool messages have more overhead
        }
        overhead = overhead_map.get(message_type, 4)

        total_tokens = content_tokens + overhead

        # Cache the result
        self._token_cache[cache_key] = total_tokens

        return total_tokens

    async def optimize_context(self, query: str, chat_history: List[BaseMessage], summaries: Optional[str],
                               tool_results: List[BaseMessage], resources: List[Dict[str, Any]]) -> OptimizedContext:
        """
        Rank and select context elements to fit token budget.
        
        Implements prioritization strategy:
        1. Always include recent messages (up to recent_message_count)
        2. Rank and include relevant historical messages --> #TODO: Do we really need this becasue we have summaries already does the older meaages relaly help ? becasue latets message stakes most priority and we can have rollling summaries right why do we need older message aagain ? help me undertan dhere, also check if it is being usedd at the final prompt builde rmessgae ?
        3. Include tool results (prioritize recent, truncate if needed)
        4. Include summaries if space permits
        5. Include resources (rank by relevance if reranker available)
        
        Args:
            query: Current user query for relevance ranking
            chat_history: List of previous conversation messages
            summaries: Optional summary text from long-term memory
            tool_results: List of tool execution result messages
            resources: List of resource dictionaries
            
        Returns:
            OptimizedContext with selected elements within token budget
        """
        #TODO: in order to get greater relevence and make sure we have the token budgeting with in the same limits should we summarize it to
        # lesser tokens before we make a final call if there are ay overlapping sentences or overlaping numners with out lossing relevenace?
        # what do you think ? or are we making it more complicated?
        # Track token usage and dropped elements
        used_tokens = 0
        ranking_scores = {}
        dropped_elements = {"messages": 0, "tool_results": 0, "resources": 0, "summary_truncated": False}

        # Count query tokens (always included) with message overhead
        query_tokens = self.token_counter(query) + 4  # Add overhead for message formatting
        used_tokens += query_tokens

        # Step 1: Always preserve recent messages
        recent_messages = chat_history[-self.recent_message_count:] if len(
            chat_history) > self.recent_message_count else chat_history
        older_messages = chat_history[:-self.recent_message_count] if len(
            chat_history) > self.recent_message_count else []

        selected_messages = []
        for msg in recent_messages:
            msg_tokens = self._count_message_tokens(msg)
            if used_tokens + msg_tokens <= self.max_tokens:
                selected_messages.append(msg)
                used_tokens += msg_tokens
                ranking_scores[f"recent_msg_{len(selected_messages)}"] = 1.0
            else:
                logger.warning(
                    f"Cannot fit all recent messages within budget. Used: {used_tokens}, Needed: {msg_tokens}")
                dropped_elements["messages"] += 1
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
                    dropped_elements["messages"] += 1

        # Step 3: Include tool results (prioritize recent, truncate if needed)
        selected_tool_results = []
        if tool_results and used_tokens < self.max_tokens:
            available_tokens = self.max_tokens - used_tokens
            #TODO: sometime we will have large tool results data then its not good to send all that to llm pinove phase right, do you think we need to summarize
            # the resutlts with LLm call before we send the final llm that can save tokens and adds more relvenace for the final call isnt it? lets disucss? ?
            selected_tool_results, dropped_count = self._prioritize_tool_results(tool_results, available_tokens)
            dropped_elements["tool_results"] = dropped_count

            # Count actual tokens used by selected tool results
            tool_results_tokens = sum(self._count_message_tokens(result) for result in selected_tool_results)
            # Ensure we don't exceed budget (safety check)
            if used_tokens + tool_results_tokens <= self.max_tokens:
                used_tokens += tool_results_tokens
                for i in range(len(selected_tool_results)):
                    ranking_scores[f"tool_result_{i + 1}"] = 0.9 - (i * 0.05)  # Decay score for older results
            else:
                # If truncation wasn't perfect, remove tool results
                logger.warning(f"Tool results truncation exceeded budget, skipping tool results")
                dropped_elements["tool_results"] = len(tool_results)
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
                        dropped_elements["summary_truncated"] = True

        # Step 5: Include resources (rank by relevance if reranker available)
        selected_resources = []
        if resources and used_tokens < self.max_tokens:
            ranked_resources = self._rank_resources(query, resources)

            for resource, score in ranked_resources:
                resource_text = str(resource.get("content", ""))
                # Add overhead for resource formatting (similar to messages)
                resource_tokens = self.token_counter(resource_text) + 2

                if used_tokens + resource_tokens <= self.max_tokens:
                    selected_resources.append(resource)
                    used_tokens += resource_tokens
                    ranking_scores[f"resource_{len(selected_resources)}"] = score
                else:
                    dropped_elements["resources"] += 1

        # Calculate budget utilization
        budget_utilization = used_tokens / self.max_tokens if self.max_tokens > 0 else 0.0

        logger.info(f"Context optimization complete. Used {used_tokens}/{self.max_tokens} tokens "
                    f"({budget_utilization * 100:.1f}% utilization). "
                    f"Dropped: {dropped_elements['messages']} messages, "
                    f"{dropped_elements['tool_results']} tool results, "
                    f"{dropped_elements['resources']} resources")

        return OptimizedContext(selected_messages=selected_messages, selected_summaries=selected_summaries,
            selected_tool_results=selected_tool_results, selected_resources=selected_resources,
            total_tokens=used_tokens, ranking_scores=ranking_scores, budget_utilization=budget_utilization,
            dropped_elements=dropped_elements)

    def _rank_resources(self, query: str, resources: List[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], float]]:
        """
        Rank resources by relevance to current query.
        
        If a reranker is available, uses it for semantic relevance scoring based on
        resource names and summaries. Otherwise, uses original order as relevance proxy.
        
        Args:
            query: Current user query
            resources: List of resource dictionaries
            
        Returns:
            List of (resource, score) tuples sorted by relevance (highest first)
        """
        if not resources:
            return []

        if self.reranker:
            # Use reranker for semantic relevance
            try:
                # Create searchable text from resource name and content preview
                resource_texts = []
                for resource in resources:
                    name = resource.get("name", "")
                    content = str(resource.get("content", ""))
                    # Use name + first 200 chars of content for ranking
                    preview = f"{name}: {content[:200]}"
                    resource_texts.append(preview)

                scores = self.reranker.rerank(query, resource_texts)

                # Combine resources with scores
                ranked = list(zip(resources, scores))
                ranked.sort(key=lambda x: x[1], reverse=True)
                return ranked
            except Exception as e:
                logger.warning(f"Resource reranker failed, using original order: {e}")

        # Fallback: Use original order with decreasing scores
        ranked = []
        for i, resource in enumerate(resources):
            # Score from 0.5 to 0.3 based on position
            score = 0.5 - (0.2 * (i / max(len(resources), 1)))
            ranked.append((resource, score))

        return ranked

    def _prioritize_tool_results(self, tool_results: List[BaseMessage], max_tokens: int) -> Tuple[
        List[BaseMessage], int]:
        """
        Prioritize and truncate tool results to fit token budget.
        
        Strategy:
        1. Most recent tool results are prioritized (usually most relevant)
        2. Keep recent results in full if possible
        3. Truncate older results if needed
        4. Track how many results were dropped
        
        Args:
            tool_results: List of tool result messages
            max_tokens: Maximum tokens available for tool results
            
        Returns:
            Tuple of (selected tool results, count of dropped results)
        """
        if not tool_results:
            return [], 0

        # Calculate total tokens needed
        total_tokens = sum(self._count_message_tokens(msg) for msg in tool_results)

        # If all results fit, return them as-is
        if total_tokens <= max_tokens:
            return tool_results, 0

        # Otherwise, prioritize recent results
        selected = []
        remaining_tokens = max_tokens
        dropped_count = 0

        # Process in reverse (newest first) to prioritize recent results
        for result in reversed(tool_results):
            result_tokens = self._count_message_tokens(result)

            if result_tokens <= remaining_tokens:
                # Result fits, include as-is
                selected.insert(0, result)  # Maintain chronological order
                remaining_tokens -= result_tokens
            elif remaining_tokens > 100:  # Truncate if we have meaningful space
                # Truncate this result and stop
                truncated_content = self._truncate_text(str(result.content), remaining_tokens)
                truncated_msg = self._create_message_from_type(result, truncated_content)
                selected.insert(0, truncated_msg)
                dropped_count += 1
                break  # Stop after first truncation
            else:
                # No more space, count as dropped
                dropped_count += 1

        # Count remaining unprocessed results as dropped
        dropped_count += len(tool_results) - len(selected) - (1 if dropped_count > 0 else 0)

        return selected, dropped_count

    def _create_message_from_type(self, original: BaseMessage, content: str) -> BaseMessage:
        """
        Create a new message of the same type as the original with new content.
        
        Args:
            original: Original message to copy type from
            content: New content for the message
            
        Returns:
            New message with same type but different content
        """
        if isinstance(original, HumanMessage):
            return HumanMessage(content=content)
        elif isinstance(original, AIMessage):
            return AIMessage(content=content)
        elif isinstance(original, SystemMessage):
            return SystemMessage(content=content)
        else:
            # Default to AIMessage for unknown types
            return AIMessage(content=content)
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

    def _truncate_tool_results(self, tool_results: List[BaseMessage], max_tokens: int) -> List[BaseMessage]:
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
                truncated_content = self._truncate_text(str(result.content), tokens_per_result)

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
