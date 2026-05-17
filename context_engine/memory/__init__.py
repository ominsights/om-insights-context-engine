"""Context Engine memory package.

Memory owns conversation state only:
- ``context_loading``: pre-LLM session reads and cross-session summary loading
- ``compression``: summary/compression strategies that receive LLM dependencies
- ``persistence``: post-turn session and summary writes
- ``session_memory`` / ``business_memory``: storage adapters

External HTTP adapters live under ``integrations/``. LLM provider wrappers live
under ``llm/``.
"""
