# context_engine/memory/compression/token_aware_llm.py
"""
Token-aware LLM wrapper for LangChain memory compatibility.

LangChain's ConversationSummaryBufferMemory calls get_num_tokens_from_messages()
to decide when to prune the buffer. ChatOpenAI raises NotImplementedError for
newer models (gpt-4.1, gpt-4o, etc.) because they use cl100k_base encoding
which LangChain hasn't mapped.

This wrapper overrides that method using tiktoken directly, making it compatible
with any OpenAI model regardless of LangChain's internal model mapping.
"""

from typing import List

import tiktoken
from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI

from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine.token-counter")

# cl100k_base covers all current OpenAI chat models (gpt-4, gpt-4o, gpt-4.1, etc.)
_ENCODING = tiktoken.get_encoding("cl100k_base")
# Overhead per message per OpenAI's token counting spec
_TOKENS_PER_MESSAGE = 4
_TOKENS_PER_REPLY_OVERHEAD = 3


class TokenAwareChatOpenAI(ChatOpenAI):
    """
    ChatOpenAI with a working get_num_tokens_from_messages() implementation.

    Drop-in replacement for ChatOpenAI wherever LangChain memory is used.
    Uses tiktoken cl100k_base directly — works for all current OpenAI models.
    """

    def get_num_tokens_from_messages(self, messages: List[BaseMessage]) -> int:
        """
        Count tokens for a list of LangChain messages using tiktoken.

        Follows OpenAI's token counting spec:
        - 4 tokens overhead per message (role + content framing)
        - 3 tokens overhead for the reply primer
        """
        total = _TOKENS_PER_REPLY_OVERHEAD
        for message in messages:
            total += _TOKENS_PER_MESSAGE
            content = getattr(message, "content", "") or ""
            if isinstance(content, str):
                total += len(_ENCODING.encode(content))
            elif isinstance(content, list):
                # Multi-modal content (text + images)
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        total += len(_ENCODING.encode(part.get("text", "")))
        return total

    def get_num_tokens(self, text: str) -> int:
        """Count tokens for a plain string."""
        return len(_ENCODING.encode(text))
