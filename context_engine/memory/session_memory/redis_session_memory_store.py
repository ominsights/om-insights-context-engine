# context_engine/memory/redis_session_memory_store.py
"""Redis-backed session memory store with graceful fallback.

This module provides RedisSessionMemoryStore for short-term session memory
with sliding TTL. Uses StructuredLogger for consistent JSON logging with
automatic trace_id correlation.

Keys are structured as: {prefix}:sess:{biz}:{user}:{sid}:history|meta
When user_id is None, uses "anon" as placeholder for backward compatibility.
"""
from __future__ import annotations
import json
import time
from typing import List, Optional, Dict, Any
from glide import GlideClusterClient

from shared_layer.logging.structured_logger import StructuredLogger
from context_engine.models.session import SessionContext, ChatMessage
from .session_memory_store import SessionMemoryStore
from .inmemory_session_memory_store import InMemorySessionMemoryStore

logger = StructuredLogger.get_logger()


class RedisSessionMemoryStore(SessionMemoryStore):
    """
    Short-term session memory with sliding TTL.
    
    Keys per session (includes user_id for per-user isolation):
      - <prefix>:sess:{biz}:{user}:{sid}:history  (Redis LIST of JSON messages)
      - <prefix>:sess:{biz}:{user}:{sid}:meta     (Redis HASH with timestamps)
      - <prefix>:user_sessions:{biz}:{user}       (Redis SET of session_ids)
    
    Uses StructuredLogger for consistent JSON logging with trace_id correlation.
    Includes graceful fallback to in-memory store when Redis is unavailable.
    """

    def __init__(
        self,
        redis_client: GlideClusterClient,
        *,
        ttl_seconds: int = 60 * 60 * 24,
        max_messages: int = 50,
        key_prefix: str = "ctxeng",
        touch_on_load: bool = True,
    ) -> None:
        self.r = redis_client
        self.ttl = ttl_seconds
        self.max_messages = max_messages
        self.prefix = key_prefix
        self.touch_on_load = touch_on_load
        
        self._fallback_store = InMemorySessionMemoryStore(
            ttl_seconds=ttl_seconds,
            max_messages=max_messages,
            start_background_gc=True
        )
        self._redis_available = True
        self._last_health_check = time.time()
        self._health_check_interval = 60

    def _check_redis_health(self) -> bool:
        now = time.time()
        if (now - self._last_health_check) < self._health_check_interval:
            return self._redis_available
        
        self._last_health_check = now
        try:
            self.r.ping()
            if not self._redis_available:
                logger.info("Redis connection restored", component="RedisSessionMemoryStore")
            self._redis_available = True
            return True
        except Exception as e:
            if self._redis_available:
                logger.warning(f"Redis unavailable, using fallback: {e}", component="RedisSessionMemoryStore")
            self._redis_available = False
            return False

    def _user_key(self, user_id: Optional[str]) -> str:
        """Normalize user_id for key construction.
        
        BACKWARD COMPATIBILITY: When user_id is None, we use empty string
        to maintain compatibility with sessions created before user_id was added.
        This ensures old sessions (keyed without user_id) are still accessible.
        """
        return user_id if user_id else ""

    def _history_key(self, biz: str, sid: str, user_id: Optional[str] = None) -> str:
        user_part = self._user_key(user_id)
        if user_part:
            return f"{self.prefix}:sess:{biz}:{user_part}:{sid}:history"
        # Backward compatible key (no user_id segment)
        return f"{self.prefix}:sess:{biz}:{sid}:history"

    def _meta_key(self, biz: str, sid: str, user_id: Optional[str] = None) -> str:
        user_part = self._user_key(user_id)
        if user_part:
            return f"{self.prefix}:sess:{biz}:{user_part}:{sid}:meta"
        # Backward compatible key (no user_id segment)
        return f"{self.prefix}:sess:{biz}:{sid}:meta"

    def _user_sessions_key(self, biz: str, user_id: str) -> str:
        return f"{self.prefix}:user_sessions:{biz}:{user_id}"


    def load_context(self, business_id: str, session_id: str, user_id: Optional[str] = None) -> Optional[SessionContext]:
        if not self._check_redis_health():
            return self._fallback_store.load_context(business_id, session_id, user_id)
        
        try:
            hk = self._history_key(business_id, session_id, user_id)
            mk = self._meta_key(business_id, session_id, user_id)

            pipe = self.r.pipeline()
            pipe.lrange(hk, -self.max_messages, -1)
            pipe.hgetall(mk)
            history_raw, meta = pipe.execute()

            if not history_raw:
                return None

            messages: List[ChatMessage] = [self._deserialize_msg(x) for x in history_raw]

            if self.touch_on_load:
                now = int(time.time())
                pipe = self.r.pipeline()
                pipe.hset(mk, mapping={"last_access_ts": now})
                pipe.expire(hk, self.ttl)
                pipe.expire(mk, self.ttl)
                pipe.execute()

            return SessionContext(
                business_id=business_id,
                user_id=user_id,
                session_id=session_id,
                history=messages,
                meta=meta or {}
            )
        except Exception as e:
            logger.error(f"Error loading context: {e}", component="RedisSessionMemoryStore")
            return self._fallback_store.load_context(business_id, session_id, user_id)

    def save_context(self, context: SessionContext) -> None:
        if not self._check_redis_health():
            self._fallback_store.save_context(context)
            return
        
        try:
            hk = self._history_key(context.business_id, context.session_id, context.user_id)
            mk = self._meta_key(context.business_id, context.session_id, context.user_id)

            pipe = self.r.pipeline()
            pipe.delete(hk)
            if context.history:
                pipe.rpush(hk, *[self._serialize_msg(m) for m in context.history[-self.max_messages:]])
            now = int(time.time())
            pipe.hset(mk, mapping={"last_access_ts": now, "created_ts": now})
            pipe.expire(hk, self.ttl)
            pipe.expire(mk, self.ttl)
            
            # Track user sessions for listing
            if context.user_id:
                usk = self._user_sessions_key(context.business_id, context.user_id)
                pipe.sadd(usk, context.session_id)
                pipe.expire(usk, self.ttl * 7)  # Keep session list longer
            
            pipe.execute()
        except Exception as e:
            logger.error(f"Error saving context: {e}", component="RedisSessionMemoryStore")
            self._fallback_store.save_context(context)

    def clear_context(self, business_id: str, session_id: str, user_id: Optional[str] = None) -> None:
        if self._check_redis_health():
            try:
                hk = self._history_key(business_id, session_id, user_id)
                mk = self._meta_key(business_id, session_id, user_id)
                self.r.delete(hk)
                self.r.delete(mk)
                if user_id:
                    usk = self._user_sessions_key(business_id, user_id)
                    self.r.srem(usk, session_id)
            except Exception as e:
                logger.error(f"Error clearing context: {e}", component="RedisSessionMemoryStore")
        self._fallback_store.clear_context(business_id, session_id, user_id)

    def update_meta(self, business_id: str, session_id: str, meta_patch: Dict[str, Any], user_id: Optional[str] = None) -> None:
        if not self._check_redis_health():
            self._fallback_store.update_meta(business_id, session_id, meta_patch, user_id)
            return
        
        try:
            mk = self._meta_key(business_id, session_id, user_id)
            now = int(time.time())
            pipe = self.r.pipeline()
            pipe.hset(mk, mapping=meta_patch)
            pipe.hset(mk, mapping={"last_access_ts": now})
            pipe.expire(mk, self.ttl)
            pipe.execute()
        except Exception as e:
            logger.error(f"Error updating meta: {e}", component="RedisSessionMemoryStore")
            self._fallback_store.update_meta(business_id, session_id, meta_patch, user_id)

    def trim_history_keep_last(self, business_id: str, session_id: str, keep_last: int, user_id: Optional[str] = None) -> None:
        if not self._check_redis_health():
            self._fallback_store.trim_history_keep_last(business_id, session_id, keep_last, user_id)
            return
        
        try:
            hk = self._history_key(business_id, session_id, user_id)
            pipe = self.r.pipeline()
            pipe.ltrim(hk, -keep_last, -1)
            pipe.expire(hk, self.ttl)
            pipe.execute()
        except Exception as e:
            logger.error(f"Error trimming history: {e}", component="RedisSessionMemoryStore")
            self._fallback_store.trim_history_keep_last(business_id, session_id, keep_last, user_id)

    def append_messages(self, business_id: str, session_id: str, msgs: List[ChatMessage], user_id: Optional[str] = None) -> None:
        if not self._check_redis_health():
            self._fallback_store.append_messages(business_id, session_id, msgs, user_id)
            return
        
        try:
            hk = self._history_key(business_id, session_id, user_id)
            mk = self._meta_key(business_id, session_id, user_id)
            
            pipe = self.r.pipeline()
            if msgs:
                pipe.rpush(hk, *[self._serialize_msg(m) for m in msgs])
            pipe.ltrim(hk, -self.max_messages, -1)
            now = int(time.time())
            pipe.hset(mk, mapping={"last_access_ts": now})
            pipe.expire(hk, self.ttl)
            pipe.expire(mk, self.ttl)
            
            if user_id:
                usk = self._user_sessions_key(business_id, user_id)
                pipe.sadd(usk, session_id)
                pipe.expire(usk, self.ttl * 7)
            
            pipe.execute()
        except Exception as e:
            logger.error(f"Error appending messages: {e}", component="RedisSessionMemoryStore")
            self._fallback_store.append_messages(business_id, session_id, msgs, user_id)

    def list_user_sessions(self, business_id: str, user_id: str) -> List[str]:
        """List all session IDs for a user within a business."""
        if not self._check_redis_health():
            return self._fallback_store.list_user_sessions(business_id, user_id)
        
        try:
            usk = self._user_sessions_key(business_id, user_id)
            sessions = self.r.smembers(usk)
            return [s.decode() if isinstance(s, bytes) else s for s in (sessions or [])]
        except Exception as e:
            logger.error(f"Error listing sessions: {e}", component="RedisSessionMemoryStore")
            return self._fallback_store.list_user_sessions(business_id, user_id)

    @staticmethod
    def _serialize_msg(msg: ChatMessage) -> str:
        return json.dumps({
            "role": msg.role.value if hasattr(msg.role, "value") else str(msg.role),
            "content": msg.content
        })

    @staticmethod
    def _deserialize_msg(raw: bytes | str) -> ChatMessage:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        d = json.loads(raw)
        return ChatMessage(role=d["role"], content=d["content"])
