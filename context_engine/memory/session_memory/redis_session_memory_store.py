# context_engine/memory/session_memory/redis_session_memory_store.py
"""Redis-backed session memory store with graceful fallback.

This module provides RedisSessionMemoryStore for short-term session memory
with sliding TTL. Uses StructuredLogger for consistent JSON logging with
automatic trace_id correlation.

Keys use Redis hash tags to ensure all keys for a session land on the same
cluster slot (required for pipeline operations in Redis Cluster / ElastiCache Serverless):
  - {prefix}:sess:{{{biz}:{user}:{sid}}}:history
  - {prefix}:sess:{{{biz}:{user}:{sid}}}:meta
  - {prefix}:user_sessions:{biz}:{user}  (separate slot, no pipeline with above)

When user_id is None, the hash tag omits the user segment for backward compatibility.
"""
from __future__ import annotations

import json
import time
from typing import List, Optional, Dict, Any

try:
	from glide import GlideClusterClient, ClusterBatch
except ImportError:  # pragma: no cover - defensive for older local environments
	from glide import GlideClusterClient
	ClusterBatch=None

from context_engine.models.session import SessionContext, ChatMessage
from shared_layer.logging import StructuredLogger
from .inmemory_session_memory_store import InMemorySessionMemoryStore
from .base_store import BaseSessionMemoryStore

logger=StructuredLogger.get_logger("context-engine.session-memory")

_JSON_META_FIELDS = frozenset({"scope_ledger"})


class RedisSessionMemoryStore(BaseSessionMemoryStore):
	"""
	Short-term session memory with sliding TTL.
	
	Keys per session use Redis hash tags for cluster slot co-location:
	  - <prefix>:sess:{biz:user:sid}:history  (Redis LIST of JSON messages)
	  - <prefix>:sess:{biz:user:sid}:meta     (Redis HASH with timestamps)
	  - <prefix>:user_sessions:{biz}:{user}   (Redis SET — separate slot, no pipeline)
	
	Uses StructuredLogger for consistent JSON logging with trace_id correlation.
	Includes graceful fallback to in-memory store when Redis is unavailable.
	"""
	
	def __init__(self, redis_client: GlideClusterClient, *, ttl_seconds: int = 60 * 60 * 24, max_messages: int = 50,
				 key_prefix: str = "ctxeng", touch_on_load: bool = True, ) -> None:
		self.r=redis_client
		self.ttl=ttl_seconds
		self.max_messages=max_messages
		self.prefix=key_prefix
		self.touch_on_load=touch_on_load
		
		self._fallback_store=InMemorySessionMemoryStore(ttl_seconds=ttl_seconds, max_messages=max_messages,
														start_background_gc=True)
		self._redis_available=True
		self._last_health_check=time.time()
		self._health_check_interval=60
	
	def _check_redis_health(self) -> bool:
		now=time.time()
		if (now - self._last_health_check) < self._health_check_interval:
			return self._redis_available
		
		self._last_health_check=now
		try:
			self.r.ping()
			if not self._redis_available:
				logger.info("Redis connection restored", component="RedisSessionMemoryStore")
			self._redis_available=True
			return True
		except Exception as e:
			if self._redis_available:
				logger.warning(f"Redis unavailable, using fallback: {e}", component="RedisSessionMemoryStore")
			self._redis_available=False
			return False
	
	def _user_key(self, user_id: Optional[str]) -> str:
		"""Normalize user_id for key construction.
		
		BACKWARD COMPATIBILITY: When user_id is None, we use empty string
		to maintain compatibility with sessions created before user_id was added.
		This ensures old sessions (keyed without user_id) are still accessible.
		"""
		return user_id if user_id else ""
	
	def _slot_tag(self, biz: str, sid: str, user_id: Optional[str] = None) -> str:
		"""Build a Redis hash-tag so all keys for one session land on the same cluster slot.
		
		Redis Cluster hashes only the substring inside {…}, so wrapping the
		session identity in braces guarantees that history, meta, and
		user_sessions keys all resolve to the same slot — which is required
		for pipeline / MULTI operations.
		"""
		user_part=self._user_key(user_id)
		if user_part:
			return f"{{{biz}:{user_part}:{sid}}}"
		return f"{{{biz}:{sid}}}"
	
	def _history_key(self, biz: str, sid: str, user_id: Optional[str] = None) -> str:
		tag=self._slot_tag(biz, sid, user_id)
		return f"{self.prefix}:sess:{tag}:history"
	
	def _meta_key(self, biz: str, sid: str, user_id: Optional[str] = None) -> str:
		tag=self._slot_tag(biz, sid, user_id)
		return f"{self.prefix}:sess:{tag}:meta"
	
	def _user_sessions_key(self, biz: str, user_id: str) -> str:
		# NOTE: user_sessions spans multiple sessions so it can't share a slot
		# with a specific session. Use individual commands (no pipeline) for this key.
		return f"{self.prefix}:user_sessions:{biz}:{user_id}"
	
	def load_context(self, business_id: str, session_id: str, user_id: Optional[str] = None) -> Optional[
		SessionContext]:
		if not self._check_redis_health():
			return self._fallback_store.load_context(business_id, session_id, user_id)
		
		try:
			hk=self._history_key(business_id, session_id, user_id)
			mk=self._meta_key(business_id, session_id, user_id)
			
			pipe=self.r.pipeline()
			pipe.lrange(hk, -self.max_messages, -1)
			pipe.hgetall(mk)
			history_raw, meta=pipe.execute()
			
			if not history_raw:
				return None
			
			messages: List[ChatMessage]=[self._deserialize_msg(x) for x in history_raw]
			
			if self.touch_on_load:
				now=int(time.time())
				pipe=self.r.pipeline()
				pipe.hset(mk, mapping={"last_access_ts": now})
				pipe.expire(hk, self.ttl)
				pipe.expire(mk, self.ttl)
				pipe.execute()
			
			return SessionContext(business_id=business_id, user_id=user_id, session_id=session_id, history=messages,
								  meta=self._decode_meta_mapping(meta or {}))
		except Exception as e:
			logger.error(f"Error loading context: {e}", component="RedisSessionMemoryStore")
			return self._fallback_store.load_context(business_id, session_id, user_id)
	
	def save_context(self, context: SessionContext) -> None:
		if not self._check_redis_health():
			self._fallback_store.save_context(context)
			return
		
		try:
			hk=self._history_key(context.business_id, context.session_id, context.user_id)
			mk=self._meta_key(context.business_id, context.session_id, context.user_id)
			now=int(time.time())
			serialized=[self._serialize_msg(m) for m in context.history[-self.max_messages:]] if context.history else []
			self._save_context_atomic(
				history_key=hk,
				meta_key=mk,
				serialized_messages=serialized,
				meta_mapping=self._encode_meta_mapping(context.meta or {}),
				now=now,
			)
			
			# Track user sessions separately (different hash slot)
			if context.user_id:
				usk=self._user_sessions_key(context.business_id, context.user_id)
				self.r.sadd(usk, context.session_id)
				self.r.expire(usk, self.ttl * 7)  # Keep session list longer
		except Exception as e:
			logger.error(f"Error saving context: {e}", component="RedisSessionMemoryStore")
			self._fallback_store.save_context(context)
	
	def clear_context(self, business_id: str, session_id: str, user_id: Optional[str] = None) -> None:
		if self._check_redis_health():
			try:
				hk=self._history_key(business_id, session_id, user_id)
				mk=self._meta_key(business_id, session_id, user_id)
				self.r.delete(hk)
				self.r.delete(mk)
				if user_id:
					usk=self._user_sessions_key(business_id, user_id)
					self.r.srem(usk, session_id)
			except Exception as e:
				logger.error(f"Error clearing context: {e}", component="RedisSessionMemoryStore")
		self._fallback_store.clear_context(business_id, session_id, user_id)
	
	def update_meta(self, business_id: str, session_id: str, meta_patch: Dict[str, Any],
					user_id: Optional[str] = None) -> None:
		if not self._check_redis_health():
			self._fallback_store.update_meta(business_id, session_id, meta_patch, user_id)
			return
		
		try:
			mk=self._meta_key(business_id, session_id, user_id)
			now=int(time.time())
			current_meta=self._decode_meta_mapping(self.r.hgetall(mk) or {})
			merged_patch=self._merge_meta_patch(current_meta, meta_patch or {})
			pipe=self.r.pipeline()
			pipe.hset(mk, mapping=self._encode_meta_mapping(merged_patch))
			pipe.hset(mk, mapping={"last_access_ts": now})
			pipe.expire(mk, self.ttl)
			pipe.execute()
		except Exception as e:
			logger.error(f"Error updating meta: {e}", component="RedisSessionMemoryStore")
			self._fallback_store.update_meta(business_id, session_id, meta_patch, user_id)
	
	def trim_history_keep_last(self, business_id: str, session_id: str, keep_last: int,
							   user_id: Optional[str] = None) -> None:
		if not self._check_redis_health():
			self._fallback_store.trim_history_keep_last(business_id, session_id, keep_last, user_id)
			return
		
		try:
			hk=self._history_key(business_id, session_id, user_id)
			pipe=self.r.pipeline()
			pipe.ltrim(hk, -keep_last, -1)
			pipe.expire(hk, self.ttl)
			pipe.execute()
		except Exception as e:
			logger.error(f"Error trimming history: {e}", component="RedisSessionMemoryStore")
			self._fallback_store.trim_history_keep_last(business_id, session_id, keep_last, user_id)
	
	def append_messages(self, business_id: str, session_id: str, msgs: List[ChatMessage],
						user_id: Optional[str] = None) -> None:
		if not self._check_redis_health():
			self._fallback_store.append_messages(business_id, session_id, msgs, user_id)
			return
		
		try:
			hk=self._history_key(business_id, session_id, user_id)
			mk=self._meta_key(business_id, session_id, user_id)
			
			# Pipeline for same-slot keys (history + meta share hash tag)
			pipe=self.r.pipeline()
			if msgs:
				pipe.rpush(hk, *[self._serialize_msg(m) for m in msgs])
			pipe.ltrim(hk, -self.max_messages, -1)
			now=int(time.time())
			pipe.hset(mk, mapping={"last_access_ts": now})
			pipe.expire(hk, self.ttl)
			pipe.expire(mk, self.ttl)
			pipe.execute()
			
			# Track user sessions separately (different hash slot)
			if user_id:
				usk=self._user_sessions_key(business_id, user_id)
				self.r.sadd(usk, session_id)
				self.r.expire(usk, self.ttl * 7)
		except Exception as e:
			logger.error(f"Error appending messages: {e}", component="RedisSessionMemoryStore")
			self._fallback_store.append_messages(business_id, session_id, msgs, user_id)
	
	def list_user_sessions(self, business_id: str, user_id: str) -> List[str]:
		"""List all session IDs for a user within a business."""
		if not self._check_redis_health():
			return self._fallback_store.list_user_sessions(business_id, user_id)
		
		try:
			usk=self._user_sessions_key(business_id, user_id)
			sessions=self.r.smembers(usk)
			return [s.decode() if isinstance(s, bytes) else s for s in (sessions or [])]
		except Exception as e:
			logger.error(f"Error listing sessions: {e}", component="RedisSessionMemoryStore")
			return self._fallback_store.list_user_sessions(business_id, user_id)
	
	@staticmethod
	def _serialize_msg(msg: ChatMessage) -> str:
		return json.dumps(
			{
				"role": msg.role.value if hasattr(msg.role, "value") else str(msg.role),
				"content": msg.content,
				"meta": msg.meta or {},
			}
		)

	@staticmethod
	def _deserialize_msg(raw: bytes | str) -> ChatMessage:
		if isinstance(raw, bytes):
			raw=raw.decode("utf-8")
		d=json.loads(raw)
		return ChatMessage(role=d["role"], content=d["content"], meta=d.get("meta") or {})

	@staticmethod
	def _coerce_int(value: Any) -> Optional[int]:
		try:
			if value is None or value=="":
				return None
			return int(value)
		except (TypeError, ValueError):
			return None

	def _merge_meta_patch(self, current_meta: Dict[str, Any], meta_patch: Dict[str, Any]) -> Dict[str, Any]:
		merged=dict(current_meta or {})
		patch=dict(meta_patch or {})
		current_total=self._coerce_int(current_meta.get("total_turns"))
		incoming_total=self._coerce_int(patch.get("total_turns"))
		current_summary_turn=self._coerce_int(current_meta.get("rolling_summary_turn")) or 0
		incoming_summary_turn=self._coerce_int(patch.get("rolling_summary_turn"))

		merged.update(patch)

		if current_total is not None and incoming_total is not None and incoming_total < current_total:
			merged["total_turns"]=current_meta.get("total_turns", current_total)
			if "turn_count" in current_meta:
				merged["turn_count"]=current_meta["turn_count"]

		if incoming_total is None and current_total is not None:
			merged["total_turns"]=current_meta.get("total_turns", current_total)

		if incoming_summary_turn is None:
			if "rolling_summary" in current_meta:
				merged["rolling_summary"]=current_meta["rolling_summary"]
			if "rolling_summary_turn" in current_meta:
				merged["rolling_summary_turn"]=current_meta["rolling_summary_turn"]
		elif incoming_summary_turn < current_summary_turn:
			merged["rolling_summary"]=current_meta.get("rolling_summary", "")
			merged["rolling_summary_turn"]=current_meta.get("rolling_summary_turn", current_summary_turn)

		return merged

	@classmethod
	def _encode_meta_mapping(cls, meta: Dict[str, Any]) -> Dict[str, Any]:
		encoded: Dict[str, Any] = {}
		for key, value in (meta or {}).items():
			safe_key = key.decode("utf-8") if isinstance(key, bytes) else str(key)
			if isinstance(value, bytes):
				encoded[safe_key] = value.decode("utf-8")
			elif isinstance(value, (dict, list)):
				encoded[safe_key] = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
			else:
				encoded[safe_key] = value
		return encoded

	@classmethod
	def _decode_meta_mapping(cls, meta: Dict[str, Any]) -> Dict[str, Any]:
		decoded: Dict[str, Any] = {}
		for key, value in (meta or {}).items():
			safe_key = key.decode("utf-8") if isinstance(key, bytes) else str(key)
			safe_value = value.decode("utf-8") if isinstance(value, bytes) else value
			if safe_key in _JSON_META_FIELDS and isinstance(safe_value, str):
				try:
					decoded[safe_key] = json.loads(safe_value)
				except json.JSONDecodeError:
					decoded[safe_key] = []
			else:
				decoded[safe_key] = safe_value
		return decoded

	def _save_context_atomic(
		self,
		*,
		history_key: str,
		meta_key: str,
		serialized_messages: List[str],
		meta_mapping: Dict[str, Any],
		now: int,
	) -> None:
		"""Persist session history + meta in one atomic batch when GLIDE supports it."""
		stored_meta = {**dict(meta_mapping or {}), "last_access_ts": now, "created_ts": now}
		if ClusterBatch is not None and hasattr(self.r, "exec"):
			try:
				batch=ClusterBatch(is_atomic=True)
				batch.delete(history_key)
				if serialized_messages:
					batch.rpush(history_key, serialized_messages)
				batch.hset(meta_key, stored_meta)
				batch.expire(history_key, self.ttl)
				batch.expire(meta_key, self.ttl)
				self.r.exec(batch, False)
				return
			except Exception as exc:
				logger.warning(
					f"Atomic batch save failed, falling back to pipeline: {exc}",
					component="RedisSessionMemoryStore",
					redis_atomic_supported=False,
				)
		
		# Fallback: best-effort non-atomic pipeline for older clients.
		pipe=self.r.pipeline()
		pipe.delete(history_key)
		if serialized_messages:
			pipe.rpush(history_key, *serialized_messages)
		pipe.hset(meta_key, mapping=stored_meta)
		pipe.expire(history_key, self.ttl)
		pipe.expire(meta_key, self.ttl)
		pipe.execute()
