"""Context Engine memory package.

Subpackages keep read, write, compression, and storage concerns separate:
- ``context_loading``: pre-LLM session and parallel context reads
- ``compression``: summary/compression strategies and token-aware LLM helpers
- ``persistence``: post-turn memory writes
- ``session_memory`` / ``business_memory``: storage adapters
"""
