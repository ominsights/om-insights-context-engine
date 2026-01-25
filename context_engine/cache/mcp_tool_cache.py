"""
MCP Tool Result Cache implementation.
Caches MCP tool execution results with tool-specific TTL.
"""
import asyncio
import hashlib
import json
from collections import OrderedDict
from datetime import datetime
from typing import Optional, Dict, Any

from redis.asyncio import Redis as AsyncRedis

from context_engine.models.cache_models import ToolCacheEntry
from shared_layer.cache import BaseCache
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("mcp-tool-cache")


class MCPToolCache(BaseCache):
    """
    Caches MCP tool execution results with tool-specific TTL.
    Uses deterministic cache key generation from tool name and arguments.
    """

    def __init__(self, redis_client: AsyncRedis, default_ttl: int = 300,
                 tool_ttl_config: Optional[Dict[str, int]] = None):
        """
        Initialize MCP tool cache.
        
        Args:
            redis_client: Async Redis client for storage
            default_ttl: Default TTL in seconds (default: 300 = 5 minutes)
            tool_ttl_config: Tool-specific TTL overrides (tool_name -> ttl_seconds)
        """
        self.redis_client = redis_client
        self.default_ttl = default_ttl
        self.tool_ttl_config = tool_ttl_config or {}

        # Redis key prefixes
        self.cache_prefix = "tool_cache"
        self.stats_key = f"{self.cache_prefix}:stats"

        # Statistics tracking
        self.hits = 0
        self.misses = 0

        # In-memory fallback storage
        self._fallback_cache: OrderedDict[str, tuple[ToolCacheEntry, float]] = OrderedDict()
        self._redis_available = True
        self._last_health_check = datetime.utcnow()
        self._health_check_interval = 60  # Check every 60 seconds
        self._max_fallback_entries = 1000  # Limit fallback cache size

    def _compute_cache_key(self, tool_name: str, tool_args: Dict[str, Any], business_id: Optional[str] = None) -> str:
        """
        Generate deterministic cache key from tool name, args, and business_id.
        
        IMPORTANT: business_id is required for data isolation between businesses.
        Each business gets its own cache namespace to prevent data leakage.
        
        Args:
            tool_name: Name of the MCP tool
            tool_args: Tool arguments dictionary
            business_id: Business identifier for cache isolation (REQUIRED for security)
            
        Returns:
            Redis cache key with business isolation
        """
        # Sort args to ensure deterministic hashing
        args_str = json.dumps(tool_args, sort_keys=True)
        args_hash = hashlib.sha256(args_str.encode('utf-8')).hexdigest()[:16]

        # Include business_id in cache key for data isolation
        if business_id:
            return f"{self.cache_prefix}:{business_id}:{tool_name}:{args_hash}"
        else:
            # Fallback for backward compatibility, but log warning
            logger.warning(f"Tool cache called without business_id for {tool_name} - data isolation not guaranteed!",
                           extra={"tool_name": tool_name, "security_warning": True})
            return f"{self.cache_prefix}:_global_:{tool_name}:{args_hash}"

    def _get_ttl_for_tool(self, tool_name: str) -> int:
        """
        Get TTL for a specific tool.
        
        Args:
            tool_name: Name of the MCP tool
            
        Returns:
            TTL in seconds
        """
        return self.tool_ttl_config.get(tool_name, self.default_ttl)

    async def _check_redis_health(self) -> bool:
        """
        Check if Redis is available and healthy.
        
        Returns:
            True if Redis is available, False otherwise
        """
        # Only check periodically to avoid overhead
        now = datetime.utcnow()
        if (now - self._last_health_check).total_seconds() < self._health_check_interval:
            return self._redis_available

        self._last_health_check = now

        try:
            # Simple ping to check connectivity
            await asyncio.wait_for(self.redis_client.ping(), timeout=1.0)
            if not self._redis_available:
                logger.info("Redis connection restored for tool cache, switching from fallback mode")
            self._redis_available = True
            return True
        except Exception as e:
            if self._redis_available:
                logger.warning(f"Redis unavailable for tool cache, switching to in-memory fallback: {e}")
            self._redis_available = False
            return False

    def _fallback_get_tool_result(self, cache_key: str) -> Optional[Any]:
        """
        Get tool result from in-memory fallback cache.
        
        Args:
            cache_key: Cache key
            
        Returns:
            Cached tool result if found and not expired, None otherwise
        """
        if cache_key not in self._fallback_cache:
            return None

        entry, expiry = self._fallback_cache[cache_key]

        # Check if expired
        if datetime.utcnow().timestamp() > expiry:
            del self._fallback_cache[cache_key]
            return None

        # Update hit count and move to end (LRU)
        entry.hit_count += 1
        self._fallback_cache.move_to_end(cache_key)

        return entry.result

    def _fallback_set_tool_result(self, cache_key: str, tool_name: str, tool_args: Dict[str, Any], result: Any,
                                  ttl: int) -> bool:
        """
        Store tool result in in-memory fallback cache.
        
        Args:
            cache_key: Cache key
            tool_name: Tool name
            tool_args: Tool arguments
            result: Tool result
            ttl: Time-to-live in seconds
            
        Returns:
            True if successful
        """
        try:
            # Evict if at capacity
            if len(self._fallback_cache) >= self._max_fallback_entries:
                # Remove oldest entry (first item in OrderedDict)
                self._fallback_cache.popitem(last=False)

            # Create cache entry
            entry = ToolCacheEntry(tool_name=tool_name, tool_args=tool_args, result=result, timestamp=datetime.utcnow(),
                                   ttl=ttl, hit_count=0)

            # Compute expiry time
            expiry = datetime.utcnow().timestamp() + ttl

            # Store in fallback cache
            self._fallback_cache[cache_key] = (entry, expiry)

            return True
        except Exception as e:
            logger.error(f"Error storing in fallback tool cache: {e}")
            return False

    async def get_tool_result(self, tool_name: str, tool_args: Dict[str, Any], business_id: Optional[str] = None) -> \
            Optional[Any]:
        """
        Get cached tool result if available and not expired.
        
        Args:
            tool_name: Name of the MCP tool
            tool_args: Tool arguments dictionary
            business_id: Business identifier for cache isolation (REQUIRED)
            
        Returns:
            Cached tool result if found, None otherwise
        """
        try:
            cache_key = self._compute_cache_key(tool_name, tool_args, business_id)

            # Check Redis health and use fallback if needed
            redis_available = await self._check_redis_health()

            if not redis_available:
                # Use in-memory fallback
                result = self._fallback_get_tool_result(cache_key)
                if result is not None:
                    self.hits += 1
                    logger.info(f"Fallback tool cache hit for {tool_name}", extra={"business_id": business_id})
                    return result
                else:
                    self.misses += 1
                    return None

            data = await self.redis_client.get(cache_key)

            if data:
                entry_dict = json.loads(data)
                entry = ToolCacheEntry(**entry_dict)

                # Update hit count
                entry.hit_count += 1
                ttl = self._get_ttl_for_tool(tool_name)
                await self.redis_client.setex(cache_key, ttl, json.dumps(entry.model_dump(), default=str))

                # Update stats
                self.hits += 1
                await self._update_stats()

                logger.info(f"Tool cache hit for {tool_name} (hit_count: {entry.hit_count})",
                            extra={"business_id": business_id})

                return entry.result

            # Cache miss
            self.misses += 1
            await self._update_stats()
            return None

        except Exception as e:
            logger.error(f"Error getting tool cache for {tool_name}: {e}", extra={"business_id": business_id})
            self.misses += 1

            # Try fallback on error
            try:
                cache_key = self._compute_cache_key(tool_name, tool_args, business_id)
                result = self._fallback_get_tool_result(cache_key)
                if result is not None:
                    logger.info(f"Fallback tool cache hit after Redis error for {tool_name}",
                                extra={"business_id": business_id})
                    self.hits += 1
                    return result
            except Exception as fallback_error:
                logger.error(f"Fallback tool cache also failed: {fallback_error}")

            return None

    async def set_tool_result(self, tool_name: str, tool_args: Dict[str, Any], result: Any, ttl: Optional[int] = None,
                              business_id: Optional[str] = None) -> bool:
        """
        Cache tool result with appropriate TTL.
        
        Args:
            tool_name: Name of the MCP tool
            tool_args: Tool arguments dictionary
            result: Tool execution result
            ttl: Optional TTL override (uses tool-specific or default if None)
            business_id: Business identifier for cache isolation (REQUIRED)
            
        Returns:
            True if successful, False otherwise
        """
        try:
            cache_key = self._compute_cache_key(tool_name, tool_args, business_id)

            # Determine TTL
            if ttl is None:
                ttl = self._get_ttl_for_tool(tool_name)

            # Check Redis health and use fallback if needed
            redis_available = await self._check_redis_health()

            if not redis_available:
                # Use in-memory fallback
                success = self._fallback_set_tool_result(cache_key, tool_name, tool_args, result, ttl)
                if success:
                    logger.info(f"Cached tool result in fallback for {tool_name} with TTL {ttl}s",
                                extra={"business_id": business_id})
                return success

            # Create cache entry
            entry = ToolCacheEntry(tool_name=tool_name, tool_args=tool_args, result=result, timestamp=datetime.utcnow(),
                                   ttl=ttl, hit_count=0)

            # Store in Redis
            await self.redis_client.setex(cache_key, ttl, json.dumps(entry.model_dump(), default=str))

            logger.info(f"Cached tool result for {tool_name} with TTL {ttl}s", extra={"business_id": business_id})
            return True

        except Exception as e:
            logger.error(f"Error caching tool result for {tool_name}: {e}", extra={"business_id": business_id})

            # Try fallback on error
            try:
                cache_key = self._compute_cache_key(tool_name, tool_args, business_id)
                if ttl is None:
                    ttl = self._get_ttl_for_tool(tool_name)
                success = self._fallback_set_tool_result(cache_key, tool_name, tool_args, result, ttl)
                if success:
                    logger.info(f"Cached tool result in fallback after Redis error for {tool_name}",
                                extra={"business_id": business_id})
                return success
            except Exception as fallback_error:
                logger.error(f"Fallback tool cache also failed: {fallback_error}")

            return False

    async def get(self, key: str) -> Optional[Any]:
        """
        Retrieve a value from cache by key.
        
        Args:
            key: Cache key
            
        Returns:
            Cached value if found, None otherwise
        """
        try:
            data = await self.redis_client.get(key)
            if data:
                return json.loads(data)
            return None
        except Exception as e:
            logger.error(f"Error getting cache key {key}: {e}")
            return None

    async def set(self, key: str, value: Any, ttl: Optional[int] = None,
                  metadata: Optional[Dict[str, Any]] = None) -> bool:
        """
        Store a value in cache with optional TTL.
        
        Args:
            key: Cache key
            value: Value to cache
            ttl: Time-to-live in seconds
            metadata: Optional metadata
            
        Returns:
            True if successful, False otherwise
        """
        try:
            ttl = ttl or self.default_ttl
            await self.redis_client.setex(key, ttl, json.dumps(value, default=str))
            return True
        except Exception as e:
            logger.error(f"Error setting cache key {key}: {e}")
            return False

    async def delete(self, key: str) -> bool:
        """
        Delete a value from cache.
        
        Args:
            key: Cache key
            
        Returns:
            True if key existed and was deleted, False otherwise
        """
        try:
            result = await self.redis_client.delete(key)
            return result > 0
        except Exception as e:
            logger.error(f"Error deleting cache key {key}: {e}")
            return False

    async def exists(self, key: str) -> bool:
        """
        Check if a key exists in cache.
        
        Args:
            key: Cache key
            
        Returns:
            True if key exists, False otherwise
        """
        try:
            return await self.redis_client.exists(key) > 0
        except Exception as e:
            logger.error(f"Error checking cache key {key}: {e}")
            return False

    async def clear(self) -> bool:
        """
        Clear all tool cache entries.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            pattern = f"{self.cache_prefix}:*"
            keys = []
            async for key in self.redis_client.scan_iter(match=pattern):
                keys.append(key)

            if keys:
                await self.redis_client.delete(*keys)

            await self.redis_client.delete(self.stats_key)

            self.hits = 0
            self.misses = 0
            logger.info("Cleared tool cache")
            return True
        except Exception as e:
            logger.error(f"Error clearing tool cache: {e}")
            return False

    async def get_stats(self) -> Dict[str, Any]:
        """
        Get cache statistics.
        
        Returns:
            Dictionary containing cache statistics
        """
        try:
            # Count current entries
            pattern = f"{self.cache_prefix}:*:*"
            count = 0
            async for _ in self.redis_client.scan_iter(match=pattern):
                count += 1

            total = self.hits + self.misses
            hit_rate = self.hits / total if total > 0 else 0.0

            return {"tool_cache_hits": self.hits, "tool_cache_misses": self.misses, "hit_rate": hit_rate,
                    "current_size": count, "timestamp": datetime.utcnow().isoformat()}
        except Exception as e:
            logger.error(f"Error getting tool cache stats: {e}")
            return {}

    async def _update_stats(self) -> None:
        """Update statistics in Redis."""
        try:
            stats = await self.get_stats()
            await self.redis_client.setex(self.stats_key, 86400,  # 24 hours
                                          json.dumps(stats, default=str))
        except Exception as e:
            logger.error(f"Error updating tool cache stats: {e}")
