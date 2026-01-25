# context_engine/memory/adaptive_memory_strategy.py
"""
Adaptive Memory Strategy for dynamically selecting optimal memory storage.

This module implements an adaptive strategy that selects the appropriate
session memory store based on conversation characteristics:
- Short conversations (< 5 turns): Use in-memory storage for speed
- Long conversations (>= 5 turns): Use Redis for persistence
- Automatic migration when threshold is crossed
"""

from __future__ import annotations
import time
from datetime import timedelta
from typing import Optional
from shared_layer.logging import StructuredLogger

from context_engine.memory.session_memory.session_memory_store import SessionMemoryStore
from context_engine.models.session import SessionContext

logger = StructuredLogger.get_logger("memory-strategy")


class AdaptiveMemoryStrategy:
    """
    Selects optimal memory storage strategy based on conversation characteristics.
    
    This strategy dynamically chooses between in-memory and Redis storage based on:
    - Turn count: Short conversations use in-memory, long ones use Redis
    - Conversation age: Inactive conversations can be archived
    - Migration: Automatically migrates sessions when thresholds are crossed
    
    The adaptive approach optimizes for:
    - Performance: In-memory is faster for short conversations
    - Persistence: Redis ensures long conversations survive restarts
    - Resource efficiency: Reduces Redis load for ephemeral conversations
    """

    def __init__(
        self,
        redis_store: SessionMemoryStore,
        inmemory_store: SessionMemoryStore,
        *,
        turn_threshold: int = 5,
        archive_after_minutes: int = 30,
    ) -> None:
        """
        Initialize the Adaptive Memory Strategy.
        
        Args:
            redis_store: Redis-backed session memory store for persistence
            inmemory_store: In-memory session memory store for speed
            turn_threshold: Number of turns before migrating to Redis (default: 5)
            archive_after_minutes: Minutes of inactivity before archiving (default: 30)
        """
        self.redis_store = redis_store
        self.inmemory_store = inmemory_store
        self.turn_threshold = turn_threshold
        self.archive_after_minutes = archive_after_minutes
        
        # Track which store each session is currently using
        # Key: (business_id, session_id), Value: "inmemory" or "redis"
        self._session_store_map: dict[tuple[str, str], str] = {}
        
        logger.info(
            f"AdaptiveMemoryStrategy initialized with turn_threshold={turn_threshold}, "
            f"archive_after_minutes={archive_after_minutes}"
        )

    def select_store(
        self,
        session_id: str,
        turn_count: int,
        conversation_age: Optional[timedelta] = None,
    ) -> SessionMemoryStore:
        """
        Select appropriate memory store based on conversation state.
        
        Uses in-memory for short conversations (< turn_threshold turns),
        Redis for longer ones (>= turn_threshold turns).
        
        Args:
            session_id: Unique identifier for the conversation session
            turn_count: Number of conversation turns so far
            conversation_age: Time since conversation started (optional)
            
        Returns:
            SessionMemoryStore: The selected store (inmemory or redis)
        """
        # Short conversations use in-memory for speed
        if turn_count < self.turn_threshold:
            logger.debug(
                f"Session {session_id}: turn_count={turn_count} < {self.turn_threshold}, "
                f"selecting in-memory store"
            )
            return self.inmemory_store
        
        # Long conversations use Redis for persistence
        logger.debug(
            f"Session {session_id}: turn_count={turn_count} >= {self.turn_threshold}, "
            f"selecting Redis store"
        )
        return self.redis_store

    async def migrate_if_needed(
        self,
        business_id: str,
        session_id: str,
        from_store: SessionMemoryStore,
        to_store: SessionMemoryStore,
    ) -> bool:
        """
        Migrate session from one store to another if threshold crossed.
        
        This method handles the migration of session data when a conversation
        crosses the turn threshold and needs to move from in-memory to Redis.
        
        Args:
            business_id: Unique identifier for the business/tenant
            session_id: Unique identifier for the conversation session
            from_store: Source memory store
            to_store: Destination memory store
            
        Returns:
            bool: True if migration was performed, False if not needed or failed
        """
        # Check if stores are the same (no migration needed)
        if from_store is to_store:
            logger.debug(
                f"Session {session_id}: from_store and to_store are identical, "
                f"no migration needed"
            )
            return False
        
        try:
            # Load context from source store
            context = from_store.load_context(business_id, session_id)
            
            if context is None:
                logger.warning(
                    f"Session {session_id}: no context found in source store, "
                    f"migration skipped"
                )
                return False
            
            # Save to destination store
            to_store.save_context(context)
            
            # Clear from source store to avoid duplication
            from_store.clear_context(business_id, session_id)
            
            # Update tracking map
            key = (business_id, session_id)
            if to_store is self.redis_store:
                self._session_store_map[key] = "redis"
            else:
                self._session_store_map[key] = "inmemory"
            
            logger.info(
                f"Session {session_id}: successfully migrated from "
                f"{from_store.__class__.__name__} to {to_store.__class__.__name__}"
            )
            return True
            
        except Exception as e:
            logger.error(
                f"Session {session_id}: migration failed: {str(e)}",
                exc_info=True
            )
            return False

    def get_current_store(
        self,
        business_id: str,
        session_id: str,
    ) -> Optional[str]:
        """
        Get the current store type for a session.
        
        Args:
            business_id: Unique identifier for the business/tenant
            session_id: Unique identifier for the conversation session
            
        Returns:
            Optional[str]: "inmemory", "redis", or None if not tracked
        """
        key = (business_id, session_id)
        return self._session_store_map.get(key)

    def should_archive(
        self,
        conversation_age: timedelta,
    ) -> bool:
        """
        Determine if a conversation should be archived due to inactivity.
        
        Args:
            conversation_age: Time since last activity
            
        Returns:
            bool: True if conversation should be archived
        """
        archive_threshold = timedelta(minutes=self.archive_after_minutes)
        return conversation_age >= archive_threshold
