"""Selected-record working memory for Ask AI.

Business Service sends a trusted ``record_context`` packet once. This package
lets CE reuse that packet for same-session follow-ups when BS sends the matching
hash/version instead of the full source blocks. It does not inspect Legal,
project, or future vertical semantics.
"""

from context_engine.memory.record_context.inmemory_store import InMemoryRecordContextMemoryStore
from context_engine.memory.record_context.models import RecordContextMemoryEntry
from context_engine.memory.record_context.protocols import RecordContextMemoryStoreProtocol
from context_engine.memory.record_context.redis_store import RedisRecordContextMemoryStore

__all__ = [
    "InMemoryRecordContextMemoryStore",
    "RecordContextMemoryEntry",
    "RecordContextMemoryStoreProtocol",
    "RedisRecordContextMemoryStore",
]
