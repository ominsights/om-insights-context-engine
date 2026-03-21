"""
Redis Cache Wrapper
===================

Async Redis cache implementation for shared_layer.
Provides TTL-based caching with JSON serialization.

Usage:
    from shared_layer.cache.redis_cache import RedisCache
    
    cache = RedisCache(redis_client, prefix="context-engine")
    await cache.set("key", {"data": "value"}, ttl=300)
    value = await cache.get("key")
"""

import json
from datetime import datetime
from typing import Any, Optional, Dict

from shared_layer.cache.base_cache import BaseCache, CacheStatistics


class RedisCache(BaseCache):
	"""
	Redis-backed async cache implementation.
	
	Features:
	- Async operations
	- JSON serialization
	- TTL support
	- Key prefixing for namespace isolation
	- Statistics tracking
	"""
	
	def __init__(self, redis_client, prefix: str = "", default_ttl: int = 300, logger=None):
		"""
		Initialize Redis cache.
		
		Args:
			redis_client: Async Redis client (redis.asyncio.Redis)
			prefix: Key prefix for namespace isolation
			default_ttl: Default TTL in seconds (5 minutes)
			logger: Optional logger instance
		"""
		self.redis=redis_client
		self.prefix=prefix
		self.default_ttl=default_ttl
		self.logger=logger
		self._stats=CacheStatistics()
	
	def _make_key(self, key: str) -> str:
		"""Create prefixed key"""
		if self.prefix:
			return f"{self.prefix}:{key}"
		return key
	
	def _log(self, level: str, message: str):
		"""Log message if logger is available"""
		if self.logger:
			getattr(self.logger, level, print)(message)
	
	async def get(self, key: str) -> Optional[Any]:
		"""
		Get value from cache.
		
		Args:
			key: Cache key
		
		Returns:
			Cached value (deserialized from JSON) or None
		"""
		try:
			full_key=self._make_key(key)
			value=await self.redis.get(full_key)
			
			if value is None:
				self._stats.misses+=1
				return None
			
			self._stats.hits+=1
			
			# Try to deserialize JSON
			try:
				return json.loads(value)
			except (json.JSONDecodeError, TypeError):
				return value
		
		except Exception as e:
			self._log("error", f"Redis get error for {key}: {e}")
			self._stats.misses+=1
			return None
	
	async def set(self, key: str, value: Any, ttl: Optional[int] = None,
			metadata: Optional[Dict[str, Any]] = None) -> bool:
		"""
		Set value in cache.
		
		Args:
			key: Cache key
			value: Value to cache (will be JSON serialized)
			ttl: TTL in seconds (uses default if not specified)
			metadata: Optional metadata (stored with value)
		
		Returns:
			True if successful
		"""
		try:
			full_key=self._make_key(key)
			ttl=ttl or self.default_ttl
			
			# Wrap value with metadata if provided
			if metadata:
				cache_value={"value": value, "metadata": metadata, "cached_at": datetime.utcnow().isoformat()}
			else:
				cache_value=value
			
			# Serialize to JSON
			serialized=json.dumps(cache_value)
			
			await self.redis.setex(full_key, ttl, serialized)
			return True
		
		except Exception as e:
			self._log("error", f"Redis set error for {key}: {e}")
			return False
	
	async def delete(self, key: str) -> bool:
		"""
		Delete value from cache.
		
		Args:
			key: Cache key
		
		Returns:
			True if key was deleted
		"""
		try:
			full_key=self._make_key(key)
			result=await self.redis.delete(full_key)
			return result > 0
		except Exception as e:
			self._log("error", f"Redis delete error for {key}: {e}")
			return False
	
	async def exists(self, key: str) -> bool:
		"""
		Check if key exists in cache.
		
		Args:
			key: Cache key
		
		Returns:
			True if key exists
		"""
		try:
			full_key=self._make_key(key)
			return await self.redis.exists(full_key) > 0
		except Exception as e:
			self._log("error", f"Redis exists error for {key}: {e}")
			return False
	
	async def clear(self) -> bool:
		"""
		Clear all entries with this cache's prefix.
		
		Returns:
			True if successful
		"""
		try:
			if self.prefix:
				# Delete all keys with prefix
				pattern=f"{self.prefix}:*"
				cursor=0
				deleted=0
				
				while True:
					cursor, keys=await self.redis.scan(cursor, match=pattern, count=100)
					if keys:
						deleted+=await self.redis.delete(*keys)
					if cursor==0:
						break
				
				self._stats.evictions+=deleted
				self._log("info", f"Redis cleared {deleted} keys with prefix {self.prefix}")
			else:
				# Dangerous: clear entire database
				await self.redis.flushdb()
				self._log("warning", "Redis flushed entire database")
			
			return True
		except Exception as e:
			self._log("error", f"Redis clear error: {e}")
			return False
	
	async def get_stats(self) -> Dict[str, Any]:
		"""
		Get cache statistics.
		
		Returns:
			Dict with hits, misses, hit_rate, etc.
		"""
		self._stats.update_hit_rate()
		
		# Try to get Redis info
		try:
			info=await self.redis.info("memory")
			self._stats.size=info.get("used_memory", 0)
		except Exception:
			pass
		
		return {"hits": self._stats.hits, "misses": self._stats.misses, "hit_rate": self._stats.hit_rate,
			"evictions": self._stats.evictions, "memory_bytes": self._stats.size, "prefix": self.prefix,
			"default_ttl": self.default_ttl}
	
	async def invalidate_pattern(self, pattern: str) -> int:
		"""
		Invalidate all keys matching a pattern.
		
		Args:
			pattern: Key pattern (e.g., "tools:*")
		
		Returns:
			Number of keys deleted
		"""
		try:
			full_pattern=self._make_key(pattern)
			cursor=0
			deleted=0
			
			while True:
				cursor, keys=await self.redis.scan(cursor, match=full_pattern, count=100)
				if keys:
					deleted+=await self.redis.delete(*keys)
				if cursor==0:
					break
			
			self._stats.evictions+=deleted
			self._log("debug", f"Redis invalidated {deleted} keys matching {pattern}")
			return deleted
		
		except Exception as e:
			self._log("error", f"Redis invalidate_pattern error: {e}")
			return 0