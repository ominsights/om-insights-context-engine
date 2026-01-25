"""
Performance metrics collection and aggregation for Context Engine.
Tracks request timings, cache statistics, and token usage.
"""
import json
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
from redis.asyncio import Redis as AsyncRedis
import numpy as np

from context_engine.models.cache_models import (
    RequestTiming,
    MetricsSnapshot,
    CacheStatisticsSnapshot
)
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("performance-metrics")


class PerformanceMetrics:
    """
    Collects and exposes performance metrics for monitoring.
    
    Tracks:
    - Request timing breakdowns
    - Cache hit/miss rates
    - Token usage and compression savings
    - Percentile calculations (p95, p99)
    
    Stores metrics in Redis with time-based bucketing for efficient aggregation.
    """
    
    def __init__(
        self,
        redis_client: AsyncRedis,
        retention_hours: int = 24
    ):
        """
        Initialize performance metrics collector.
        
        Args:
            redis_client: Async Redis client for storage
            retention_hours: How long to retain metrics (default: 24 hours)
        """
        self.redis_client = redis_client
        # Ensure retention_hours is an int, not a provider or None
        self.retention_hours = int(retention_hours) if retention_hours is not None else 24
        
        # Redis key prefixes
        self.metrics_prefix = "metrics"
        self.timings_key = f"{self.metrics_prefix}:timings"
        self.cache_stats_key = f"{self.metrics_prefix}:cache_stats"
        self.token_stats_key = f"{self.metrics_prefix}:token_stats"
    
    async def record_request(
        self,
        session_id: str,
        stage_timings: Dict[str, float],
        cache_hit: bool,
        token_usage: Dict[str, int],
        compression_ratio: Optional[float] = None
    ) -> None:
        """
        Record metrics for a single request.
        
        Args:
            session_id: Session identifier
            stage_timings: Dictionary of stage name to duration in seconds
            cache_hit: Whether this was a cache hit
            token_usage: Dictionary with 'input', 'output', 'total' token counts
            compression_ratio: Optional compression ratio if compression occurred
        """
        try:
            timestamp = datetime.utcnow()
            
            # Create timing record
            timing = RequestTiming(**stage_timings)
            
            # Store timing data
            timing_record = {
                "session_id": session_id,
                "timestamp": timestamp.isoformat(),
                "cache_hit": cache_hit,
                **timing.model_dump()
            }
            
            # Add to timings list with score as timestamp
            await self.redis_client.zadd(
                self.timings_key,
                {json.dumps(timing_record, default=str): timestamp.timestamp()}
            )
            
            # Store cache statistics
            cache_stat_key = f"{self.cache_stats_key}:{timestamp.strftime('%Y%m%d%H')}"
            await self.redis_client.hincrby(
                cache_stat_key,
                "hits" if cache_hit else "misses",
                1
            )
            await self.redis_client.expire(
                cache_stat_key,
                self.retention_hours * 3600
            )
            
            # Store token statistics
            token_stat_key = f"{self.token_stats_key}:{timestamp.strftime('%Y%m%d%H')}"
            await self.redis_client.hincrby(
                token_stat_key,
                "input_tokens",
                token_usage.get("input", 0)
            )
            await self.redis_client.hincrby(
                token_stat_key,
                "output_tokens",
                token_usage.get("output", 0)
            )
            await self.redis_client.hincrby(
                token_stat_key,
                "total_tokens",
                token_usage.get("total", 0)
            )
            
            if compression_ratio is not None:
                # Store compression ratio as a list for averaging
                compression_key = f"{token_stat_key}:compression_ratios"
                await self.redis_client.rpush(
                    compression_key,
                    str(compression_ratio)
                )
                await self.redis_client.expire(
                    compression_key,
                    self.retention_hours * 3600
                )
            
            await self.redis_client.expire(
                token_stat_key,
                self.retention_hours * 3600
            )
            
            # Clean up old entries
            await self._cleanup_old_entries(timestamp)
            
            logger.debug(
                f"Recorded metrics for session {session_id}: "
                f"total_time={timing.total_time:.3f}s, cache_hit={cache_hit}"
            )
            
        except Exception as e:
            logger.error(f"Error recording request metrics: {e}")
    
    async def get_metrics(
        self,
        time_window: Optional[timedelta] = None
    ) -> MetricsSnapshot:
        """
        Get aggregated metrics for time window.
        
        Args:
            time_window: Time window to aggregate (default: 1 hour)
            
        Returns:
            MetricsSnapshot with aggregated metrics
        """
        try:
            if time_window is None:
                time_window = timedelta(hours=1)
            
            cutoff_time = datetime.utcnow() - time_window
            cutoff_timestamp = cutoff_time.timestamp()
            
            # Get timing records within window
            timing_records = await self.redis_client.zrangebyscore(
                self.timings_key,
                cutoff_timestamp,
                "+inf"
            )
            
            if not timing_records:
                return MetricsSnapshot()
            
            # Parse timing records
            timings = []
            cache_hits = 0
            cache_misses = 0
            
            for record_bytes in timing_records:
                record = json.loads(record_bytes)
                timings.append(record)
                if record.get("cache_hit", False):
                    cache_hits += 1
                else:
                    cache_misses += 1
            
            # Calculate response time statistics
            total_times = [t["total_time"] for t in timings]
            avg_response_time = float(np.mean(total_times))
            p95_response_time = float(np.percentile(total_times, 95))
            p99_response_time = float(np.percentile(total_times, 99))
            
            # Calculate cache hit rate
            total_requests = cache_hits + cache_misses
            cache_hit_rate = cache_hits / total_requests if total_requests > 0 else 0.0
            
            # Calculate average stage timings
            stage_timings = {}
            for stage in ["cache_check_time", "memory_load_time", "tool_execution_time",
                         "context_optimization_time", "llm_time", "persistence_time"]:
                stage_values = [t.get(stage, 0.0) for t in timings]
                stage_timings[stage] = float(np.mean(stage_values))
            
            # Get token statistics
            token_savings = await self._calculate_token_savings(time_window)
            compression_ratio = await self._calculate_avg_compression_ratio(time_window)
            
            return MetricsSnapshot(
                total_requests=total_requests,
                cache_hit_rate=cache_hit_rate,
                avg_response_time=avg_response_time,
                p95_response_time=p95_response_time,
                p99_response_time=p99_response_time,
                stage_timings=stage_timings,
                token_savings=token_savings,
                compression_ratio=compression_ratio,
                timestamp=datetime.utcnow()
            )
            
        except Exception as e:
            logger.error(f"Error getting metrics: {e}")
            return MetricsSnapshot()
    
    async def _calculate_token_savings(self, time_window: timedelta) -> int:
        """
        Calculate total token savings from compression.
        
        Args:
            time_window: Time window to calculate over
            
        Returns:
            Total tokens saved
        """
        try:
            # Get all token stat keys within window
            cutoff_time = datetime.utcnow() - time_window
            current_time = datetime.utcnow()
            
            total_savings = 0
            
            # Iterate through hourly buckets
            current_hour = cutoff_time.replace(minute=0, second=0, microsecond=0)
            while current_hour <= current_time:
                token_stat_key = f"{self.token_stats_key}:{current_hour.strftime('%Y%m%d%H')}"
                compression_key = f"{token_stat_key}:compression_ratios"
                
                # Get compression ratios for this hour
                ratios_bytes = await self.redis_client.lrange(compression_key, 0, -1)
                if ratios_bytes:
                    ratios = [float(r) for r in ratios_bytes]
                    # Get total tokens for this hour
                    total_tokens = await self.redis_client.hget(token_stat_key, "total_tokens")
                    if total_tokens:
                        total_tokens = int(total_tokens)
                        # Estimate savings: tokens * (1 - avg_compression_ratio)
                        avg_ratio = np.mean(ratios)
                        savings = int(total_tokens * (1 - avg_ratio))
                        total_savings += savings
                
                current_hour += timedelta(hours=1)
            
            return total_savings
            
        except Exception as e:
            logger.error(f"Error calculating token savings: {e}")
            return 0
    
    async def _calculate_avg_compression_ratio(self, time_window: timedelta) -> float:
        """
        Calculate average compression ratio.
        
        Args:
            time_window: Time window to calculate over
            
        Returns:
            Average compression ratio
        """
        try:
            cutoff_time = datetime.utcnow() - time_window
            current_time = datetime.utcnow()
            
            all_ratios = []
            
            # Iterate through hourly buckets
            current_hour = cutoff_time.replace(minute=0, second=0, microsecond=0)
            while current_hour <= current_time:
                token_stat_key = f"{self.token_stats_key}:{current_hour.strftime('%Y%m%d%H')}"
                compression_key = f"{token_stat_key}:compression_ratios"
                
                ratios_bytes = await self.redis_client.lrange(compression_key, 0, -1)
                if ratios_bytes:
                    ratios = [float(r) for r in ratios_bytes]
                    all_ratios.extend(ratios)
                
                current_hour += timedelta(hours=1)
            
            if all_ratios:
                return float(np.mean(all_ratios))
            return 0.0
            
        except Exception as e:
            logger.error(f"Error calculating compression ratio: {e}")
            return 0.0
    
    async def _cleanup_old_entries(self, current_time: datetime) -> None:
        """
        Remove metrics older than retention period.
        
        Args:
            current_time: Current timestamp
        """
        try:
            cutoff_time = current_time - timedelta(hours=self.retention_hours)
            cutoff_timestamp = cutoff_time.timestamp()
            
            # Remove old timing records
            removed = await self.redis_client.zremrangebyscore(
                self.timings_key,
                "-inf",
                cutoff_timestamp
            )
            
            if removed > 0:
                logger.debug(f"Cleaned up {removed} old metric entries")
                
        except Exception as e:
            logger.error(f"Error cleaning up old metrics: {e}")
    
    async def get_cache_statistics(
        self,
        time_window: Optional[timedelta] = None
    ) -> CacheStatisticsSnapshot:
        """
        Get detailed cache statistics.
        
        Args:
            time_window: Time window to aggregate (default: 1 hour)
            
        Returns:
            CacheStatisticsSnapshot with cache metrics
        """
        try:
            if time_window is None:
                time_window = timedelta(hours=1)
            
            cutoff_time = datetime.utcnow() - time_window
            current_time = datetime.utcnow()
            
            total_hits = 0
            total_misses = 0
            
            # Iterate through hourly buckets
            current_hour = cutoff_time.replace(minute=0, second=0, microsecond=0)
            while current_hour <= current_time:
                cache_stat_key = f"{self.cache_stats_key}:{current_hour.strftime('%Y%m%d%H')}"
                
                hits = await self.redis_client.hget(cache_stat_key, "hits")
                misses = await self.redis_client.hget(cache_stat_key, "misses")
                
                if hits:
                    total_hits += int(hits)
                if misses:
                    total_misses += int(misses)
                
                current_hour += timedelta(hours=1)
            
            return CacheStatisticsSnapshot(
                semantic_cache_hits=total_hits,
                semantic_cache_misses=total_misses,
                tool_cache_hits=0,  # Would need separate tracking
                tool_cache_misses=0,
                avg_similarity_score=0.0,
                eviction_count=0,
                timestamp=datetime.utcnow()
            )
            
        except Exception as e:
            logger.error(f"Error getting cache statistics: {e}")
            return CacheStatisticsSnapshot()
    
    async def clear_metrics(self) -> bool:
        """
        Clear all stored metrics.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            # Delete all metrics keys
            await self.redis_client.delete(self.timings_key)
            
            # Delete hourly bucket keys
            pattern = f"{self.cache_stats_key}:*"
            async for key in self.redis_client.scan_iter(match=pattern):
                await self.redis_client.delete(key)
            
            pattern = f"{self.token_stats_key}:*"
            async for key in self.redis_client.scan_iter(match=pattern):
                await self.redis_client.delete(key)
            
            logger.info("Cleared all performance metrics")
            return True
            
        except Exception as e:
            logger.error(f"Error clearing metrics: {e}")
            return False
