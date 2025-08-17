# token_counter.py
import os
from typing import Optional

import tiktoken
from anthropic import Anthropic

# Create a single Anthropic client (don’t hardcode keys—use env var)
_ANTHROPIC = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

def _to_anthropic_model_name(model_id: str) -> str:
    """
    Normalize model IDs:
    - Accepts native Anthropic names, e.g., 'claude-3-haiku-20240307'
    - Accepts Bedrock-style IDs, e.g., 'anthropic.claude-3-haiku-20240307-v1:0'
      and converts to 'claude-3-haiku-20240307'
    """
    name = model_id.strip()
    if name.startswith("anthropic."):
        name = name.split("anthropic.", 1)[1]
    # Strip Bedrock version suffix like '-v1:0' or '-vN:M'
    if "-v" in name and ":" in name:
        name = name.split("-v", 1)[0]
    return name

def count_tokens_openai(text: str, model: str = "gpt-3.5-turbo") -> int:
    """
    Approximate token count for OpenAI chat models using tiktoken.
    Note: This counts plain text; chat formatting overhead is not included.
    """
    try:
        enc = tiktoken.encoding_for_model(model)
    except KeyError:
        enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text or ""))

def count_tokens_anthropic_text(text: str, model_id: str) -> int:
    """
    Use Anthropic's Token Count API for accurate counts.
    We wrap the text as a single user message, which mirrors the Messages API.
    """
    model = _to_anthropic_model_name(model_id)
    resp = _ANTHROPIC.messages.count_tokens(
        model=model,
        messages=[{"role": "user", "content": text or ""}],
    )
    # The endpoint returns input_tokens for the messages you provided
    return int(resp.input_tokens)

def count_tokens(text: str, model_id: str) -> int:
    """
    Unified entry point:
    - 'gpt-*' => OpenAI tiktoken
    - 'anthropic.*' or 'claude-*' => Anthropic Token Count API
    - fallback => rough word-based estimate
    """
    mid = (model_id or "").lower()
    if mid.startswith("gpt"):
        return count_tokens_openai(text, model=model_id)
    if mid.startswith("anthropic") or mid.startswith("claude"):
        return count_tokens_anthropic_text(text, model_id=model_id)
    # Fallback (rough)
    return len((text or "").split())