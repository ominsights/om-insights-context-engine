# This is a placeholder file
#
# 🧠 Session TTL, Cleanup, and Ranking
#
# The session_memory_store.py file is designed to manage session memory settings, focusing on efficient memory usage and cost control.
#
# Key Features:
#   • TTL-Based Cleanup: Implements Time-To-Live (TTL) settings for each session, ensuring that memory is automatically cleaned up after a specified duration. This helps in managing storage costs and maintaining system performance.
#   • Importance Scoring: Assigns scores to each memory chunk based on its importance, allowing the system to prioritize critical information. This scoring mechanism helps in identifying which pieces of memory should be retained or discarded.
#   • Selective Retention: Facilitates the retention of only the top-K insights, ensuring that the most valuable information is preserved while less important data is discarded. This approach optimizes memory usage and enhances the relevance of stored data.
#
# Future Add-ons:
#   • Dynamic TTL Adjustment: Implement logic to dynamically adjust TTL settings based on session activity or user preferences, providing more flexibility in memory management.
#   • Advanced Scoring Algorithms: Develop more sophisticated algorithms for scoring memory chunks, incorporating factors such as recency, frequency, and user feedback.
#   • Integration with Analytics: Connect memory management with analytics tools to gain insights into memory usage patterns and optimize retention strategies.
#   • Pluggable Scoring Modules: Allow for the integration of custom scoring modules, enabling businesses to tailor memory ranking to their specific needs and priorities.

# context_engine/memory/session_memory_store.py

from typing import Optional

from context_engine.models.session import SessionContext


class SessionMemoryStore:
    """
    In-memory Session Memory Store for short-term conversational history.
    Can later be extended to Redis or DynamoDB.
    """

    def __init__(self):
        self._store = {}  # key = (business_id, session_id)

    def load_context(self, business_id: str, session_id: str) -> Optional[SessionContext]:
        key = (business_id, session_id)
        return self._store.get(key)

    def save_context(self, context: SessionContext):
        key = (context.business_id, context.session_id)
        self._store[key] = context