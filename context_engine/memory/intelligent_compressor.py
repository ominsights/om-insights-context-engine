"""
Intelligent Memory Compressor for conversation history optimization.

This module provides intelligent compression of conversation history using
extractive summarization and entity preservation to maintain context quality
while reducing token count.
"""

from typing import List, Callable, Optional, Set
from dataclasses import dataclass
import re
import tiktoken
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.language_models import BaseLanguageModel


@dataclass
class CompressedHistory:
    """Result of history compression."""
    summary: str
    retained_messages: List[BaseMessage]
    original_token_count: int
    compressed_token_count: int
    compression_ratio: float
    preserved_entities: List[str]


class IntelligentMemoryCompressor:
    """
    Compresses conversation history using extractive summarization
    and entity preservation.
    
    This compressor reduces token count while maintaining context quality by:
    - Preserving recent messages in full
    - Extracting key entities (names, dates, facts) from older messages
    - Generating extractive summaries that preserve extracted entities
    - Achieving configurable compression targets (default 40% reduction)
    """
    
    def __init__(
        self,
        llm: BaseLanguageModel,
        token_counter: Optional[Callable[[str], int]] = None,
        compression_target: float = 0.6,  # Target 40% reduction
        encoding_name: str = "cl100k_base"  # OpenAI's default encoding
    ):
        """
        Initialize the Intelligent Memory Compressor.
        
        Args:
            llm: Language model for generating summaries
            token_counter: Optional custom token counting function
            compression_target: Target ratio after compression (0.6 = 40% reduction)
            encoding_name: Tiktoken encoding name for token counting
        """
        self.llm = llm
        self.compression_target = compression_target
        self.encoding_name = encoding_name
        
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
    
    def _count_message_tokens(self, messages: List[BaseMessage]) -> int:
        """
        Count total tokens in a list of messages.
        
        Args:
            messages: List of messages to count tokens for
            
        Returns:
            Total token count across all messages
        """
        total = 0
        for msg in messages:
            content = getattr(msg, 'content', '') or ''
            total += self.token_counter(str(content))
        return total
    
    def compress_history(
        self,
        messages: List[BaseMessage],
        keep_recent: int = 3
    ) -> CompressedHistory:
        """
        Compress older messages while keeping recent ones intact.
        
        This method:
        1. Separates recent messages (to keep) from older messages (to compress)
        2. Extracts key entities from older messages
        3. Generates an extractive summary preserving entities
        4. Returns compressed history with metrics
        
        Args:
            messages: List of messages to compress
            keep_recent: Number of recent messages to keep in full (default: 3)
            
        Returns:
            CompressedHistory object with summary, retained messages, and metrics
        """
        if not messages:
            return CompressedHistory(
                summary="",
                retained_messages=[],
                original_token_count=0,
                compressed_token_count=0,
                compression_ratio=1.0,
                preserved_entities=[]
            )
        
        # Calculate original token count
        original_token_count = self._count_message_tokens(messages)
        
        # If we have fewer messages than keep_recent, no compression needed
        if len(messages) <= keep_recent:
            return CompressedHistory(
                summary="",
                retained_messages=messages,
                original_token_count=original_token_count,
                compressed_token_count=original_token_count,
                compression_ratio=1.0,
                preserved_entities=[]
            )
        
        # Split messages into older (to compress) and recent (to keep)
        cutoff_index = len(messages) - keep_recent
        older_messages = messages[:cutoff_index]
        retained_messages = messages[cutoff_index:]
        
        # Extract entities from older messages
        entities = self._extract_entities(older_messages)
        
        # Generate extractive summary preserving entities
        summary = self._generate_extractive_summary(older_messages, entities)
        
        # Calculate compressed token count
        summary_tokens = self.token_counter(summary)
        retained_tokens = self._count_message_tokens(retained_messages)
        compressed_token_count = summary_tokens + retained_tokens
        
        # Calculate compression ratio
        compression_ratio = compressed_token_count / original_token_count if original_token_count > 0 else 1.0
        
        return CompressedHistory(
            summary=summary,
            retained_messages=retained_messages,
            original_token_count=original_token_count,
            compressed_token_count=compressed_token_count,
            compression_ratio=compression_ratio,
            preserved_entities=list(entities)
        )
    
    def _extract_entities(self, messages: List[BaseMessage]) -> Set[str]:
        """
        Extract key entities (names, dates, facts) from messages.
        
        Uses pattern matching to identify:
        - Capitalized words (potential names, places)
        - Dates and times
        - Numbers with context
        - Technical terms and acronyms
        
        Args:
            messages: List of messages to extract entities from
            
        Returns:
            Set of extracted entity strings
        """
        entities: Set[str] = set()
        
        for msg in messages:
            content = getattr(msg, 'content', '') or ''
            text = str(content)
            
            # Extract capitalized words (potential proper nouns)
            # Match words that start with capital letter and are 2+ chars
            capitalized = re.findall(r'\b[A-Z][a-z]{1,}\b', text)
            entities.update(capitalized)
            
            # Extract dates in various formats
            # MM/DD/YYYY, DD-MM-YYYY, Month DD, YYYY, etc.
            dates = re.findall(
                r'\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|'
                r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4}|'
                r'\d{4}-\d{2}-\d{2})\b',
                text,
                re.IGNORECASE
            )
            entities.update(dates)
            
            # Extract times (HH:MM format)
            times = re.findall(r'\b\d{1,2}:\d{2}(?::\d{2})?\s*(?:AM|PM|am|pm)?\b', text)
            entities.update(times)
            
            # Extract numbers with context (e.g., "$100", "25%", "3 items")
            numbers_with_context = re.findall(
                r'(?:\$\d+(?:,\d{3})*(?:\.\d{2})?|\d+(?:,\d{3})*(?:\.\d+)?%|\d+\s+(?:items?|users?|days?|hours?|minutes?))',
                text,
                re.IGNORECASE
            )
            entities.update(numbers_with_context)
            
            # Extract acronyms (2+ capital letters)
            acronyms = re.findall(r'\b[A-Z]{2,}\b', text)
            entities.update(acronyms)
            
            # Extract quoted text (potential important phrases)
            quoted = re.findall(r'"([^"]+)"', text)
            entities.update(quoted)
        
        # Filter out common words and very short entities
        filtered_entities = {
            e for e in entities 
            if len(e) > 1 and e.lower() not in {'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can', 'her', 'was', 'one', 'our', 'out', 'day'}
        }
        
        return filtered_entities
    
    def _generate_extractive_summary(
        self,
        messages: List[BaseMessage],
        entities: Set[str]
    ) -> str:
        """
        Generate summary preserving extracted entities.
        
        Creates a concise summary that:
        - Captures the main topics and flow of conversation
        - Explicitly includes all extracted entities
        - Maintains chronological order
        - Focuses on key information and decisions
        
        Args:
            messages: List of messages to summarize
            entities: Set of entities to preserve in summary
            
        Returns:
            Extractive summary as a string
        """
        if not messages:
            return ""
        
        # Convert messages to text format for summarization
        conversation_text = self._messages_to_text(messages)
        
        # Build prompt for extractive summarization
        entities_list = ", ".join(sorted(entities)) if entities else "none identified"
        
        prompt = f"""Summarize the following conversation concisely while preserving all key information.

IMPORTANT: Your summary MUST include these entities: {entities_list}

Conversation:
{conversation_text}

Generate a concise summary that:
1. Captures the main topics and flow
2. Includes all the entities listed above
3. Preserves key facts, decisions, and context
4. Maintains chronological order
5. Is approximately {int(len(conversation_text) * self.compression_target)} characters

Summary:"""
        
        # Generate summary using LLM
        try:
            # Use synchronous invoke
            response = self.llm.invoke(prompt)
            
            # Extract text from response
            if hasattr(response, 'content'):
                summary = response.content
            else:
                summary = str(response)
            
            return summary.strip()
        except Exception as e:
            # Fallback: create a simple concatenated summary if LLM fails
            fallback_summary = f"Previous conversation covered: {entities_list}. "
            fallback_summary += " ".join([
                self._extract_key_sentence(msg) 
                for msg in messages[:5]  # Take first 5 messages as fallback
            ])
            return fallback_summary[:500]  # Limit fallback length
    
    def _messages_to_text(self, messages: List[BaseMessage]) -> str:
        """
        Convert messages to readable text format.
        
        Args:
            messages: List of messages to convert
            
        Returns:
            Formatted text representation of messages
        """
        lines = []
        for msg in messages:
            content = getattr(msg, 'content', '') or ''
            if isinstance(msg, HumanMessage):
                lines.append(f"User: {content}")
            elif isinstance(msg, AIMessage):
                lines.append(f"Assistant: {content}")
            elif isinstance(msg, SystemMessage):
                lines.append(f"System: {content}")
            else:
                lines.append(f"Message: {content}")
        return "\n".join(lines)
    
    def _extract_key_sentence(self, message: BaseMessage) -> str:
        """
        Extract the first sentence or key phrase from a message.
        
        Args:
            message: Message to extract from
            
        Returns:
            First sentence or up to 100 characters
        """
        content = getattr(message, 'content', '') or ''
        text = str(content)
        
        # Try to get first sentence
        sentences = re.split(r'[.!?]\s+', text)
        if sentences:
            first_sentence = sentences[0].strip()
            if len(first_sentence) > 100:
                return first_sentence[:97] + "..."
            return first_sentence
        
        # Fallback: return first 100 chars
        if len(text) > 100:
            return text[:97] + "..."
        return text
