"""Context Engine memory package.

Memory owns conversation state only:
- ``context_loading``: pre-LLM session reads and cross-session memory loading
- ``compression``: summary/compression strategies that receive LLM dependencies
- ``persistence``: post-turn session and checkpoint writes
- ``session_memory`` / ``session_checkpoints``: storage adapters

External HTTP adapters live under ``adapters/``. LLM provider wrappers live
under ``llm/``.
"""
