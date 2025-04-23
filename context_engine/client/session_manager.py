# Session_manager.py (Optional but powerful)
#
# 🧠 Caches session memory locally for short-lived sessions.
#
# This module is optional and particularly useful if you’re running multiple frontend pods or functions.
#
# Responsibilities:
#   • Stores and retrieves MCPContext by session_id, enabling efficient session management.
#   • Can utilize various caching mechanisms, such as:
#     • Redis for distributed caching across multiple instances.
#     • In-memory cache for quick access in environments like AWS Lambda.
#     • AWS DynamoDB as a read-only fallback before making a call to the mcp_server.
#
# Use cases:
#   • 🧠 Low-latency repeat queries: Quickly respond to repeated queries by accessing cached session data.
#   • 🧠 Stale context detection: Identify and manage outdated session contexts to ensure data relevance.
#   • 🧠 Pre-load summaries for a given session: Prepare and cache session summaries for faster access and processing.