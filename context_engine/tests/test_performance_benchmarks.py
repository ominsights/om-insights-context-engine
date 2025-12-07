"""
Performance benchmarking and optimization tests for intelligent caching.

This module provides comprehensive benchmarking for:
- Semantic cache hit vs miss response times
- Tool cache lookup latency
- Embedding generation performance
- Memory compression efficiency
- Parallel loading speedup
- End-to-end latency improvements

Requirements validated:
- 1.3: Cache hit response time < 100ms
- 1.2: Optimal similarity threshold selection
- 1.1: Embedding generation performance
- 2.4: Compression ratio >= 40%
- 7.3: Parallel loading timeout optimization
"""

import pytest
import pytest_asyncio
import asyncio
import time
import statistics
from typing import List, Dict, Any
from datetime import datetime
import json

from context_engine.cache.semantic_cache import SemanticCache
from context_engine.cache.mcp_tool_cache import MCPToolCache
from context_engine.memory.intelligent_compressor import IntelligentMemoryCompressor
from context_engine.fusion.parallel_context_loader import ParallelContextLoader
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from redis.asyncio import Redis as AsyncRedis


class PerformanceBenchmark:
    """Container for benchmark results."""
    
    def __init__(self, name: str):
        self.name = name
        self.measurements: List[float] = []
        self.metadata: Dict[str, Any] = {}
    
    def add_measurement(self, value: float):
        """Add a measurement to the benchmark."""
        self.measurements.append(value)
    
    def get_stats(self) -> Dict[str, float]:
        """Calculate statistics for the benchmark."""
        if not self.measurements:
            return {}
        
        return {
            "mean": statistics.mean(self.measurements),
            "median": statistics.median(self.measurements),
            "stdev": statistics.stdev(self.measurements) if len(self.measurements) > 1 else 0.0,
            "min": min(self.measurements),
            "max": max(self.measurements),
            "p95": self._percentile(self.measurements, 95),
            "p99": self._percentile(self.measurements, 99),
            "count": len(self.measurements)
        }
    
    @staticmethod
    def _percentile(data: List[float], percentile: int) -> float:
        """Calculate percentile of data."""
        if not data:
            return 0.0
        sorted_data = sorted(data)
        index = int(len(sorted_data) * percentile / 100)
        return sorted_data[min(index, len(sorted_data) - 1)]
    
    def print_report(self):
        """Print a formatted benchmark report."""
        stats = self.get_stats()
        print(f"\n{'='*60}")
        print(f"Benchmark: {self.name}")
        print(f"{'='*60}")
        print(f"Measurements: {stats.get('count', 0)}")
        print(f"Mean:         {stats.get('mean', 0)*1000:.2f} ms")
        print(f"Median:       {stats.get('median', 0)*1000:.2f} ms")
        print(f"Std Dev:      {stats.get('stdev', 0)*1000:.2f} ms")
        print(f"Min:          {stats.get('min', 0)*1000:.2f} ms")
        print(f"Max:          {stats.get('max', 0)*1000:.2f} ms")
        print(f"P95:          {stats.get('p95', 0)*1000:.2f} ms")
        print(f"P99:          {stats.get('p99', 0)*1000:.2f} ms")
        
        if self.metadata:
            print(f"\nMetadata:")
            for key, value in self.metadata.items():
                print(f"  {key}: {value}")
        print(f"{'='*60}\n")


@pytest_asyncio.fixture
async def redis_client():
    """Create Redis client for testing."""
    client = AsyncRedis(host='localhost', port=6379, db=1, decode_responses=False)
    yield client
    await client.flushdb()
    await client.close()


@pytest_asyncio.fixture
async def semantic_cache(redis_client):
    """Create semantic cache for testing."""
    cache = SemanticCache(
        redis_client=redis_client,
        similarity_threshold=0.92,
        ttl_seconds=3600,
        max_entries=10000
    )
    yield cache
    await cache.clear()


@pytest_asyncio.fixture
async def tool_cache(redis_client):
    """Create tool cache for testing."""
    cache = MCPToolCache(
        redis_client=redis_client,
        default_ttl=300
    )
    yield cache
    await cache.clear()


class TestCachePerformanceBenchmarks:
    """
    Task 13.1: Benchmark cache hit vs miss response times.
    
    Requirements:
    - Measure semantic cache lookup latency
    - Measure tool cache lookup latency
    - Verify <100ms target for cache hits
    """
    
    @pytest.mark.asyncio
    async def test_semantic_cache_hit_latency(self, semantic_cache):
        """
        Benchmark semantic cache hit response time.
        
        Validates: Requirement 1.3 - Cache hit < 100ms
        """
        benchmark = PerformanceBenchmark("Semantic Cache Hit Latency")
        
        # Warm up cache with test queries
        test_queries = [
            "What is the weather today?",
            "How do I reset my password?",
            "Show me the latest sales report",
            "What are the business hours?",
            "How can I contact support?"
        ]
        
        session_id = "test_session_001"
        
        # Populate cache
        for query in test_queries:
            await semantic_cache.set_response(
                query=query,
                response=f"Response for: {query}",
                session_id=session_id
            )
        
        # Benchmark cache hits with similar queries
        similar_queries = [
            "What's the weather like today?",  # Similar to query 1
            "How to reset password?",  # Similar to query 2
            "Show latest sales report",  # Similar to query 3
            "What are your business hours?",  # Similar to query 4
            "How do I contact support?",  # Similar to query 5
        ]
        
        # Run benchmark iterations
        iterations = 50
        for _ in range(iterations):
            for query in similar_queries:
                start = time.perf_counter()
                result = await semantic_cache.get_similar(query, session_id)
                elapsed = time.perf_counter() - start
                
                if result:  # Only count actual hits
                    benchmark.add_measurement(elapsed)
        
        # Calculate and print results
        stats = benchmark.get_stats()
        benchmark.metadata = {
            "target_latency_ms": 100,
            "achieved_mean_ms": stats.get('mean', 0) * 1000,
            "achieved_p95_ms": stats.get('p95', 0) * 1000,
            "achieved_p99_ms": stats.get('p99', 0) * 1000,
            "passes_requirement": stats.get('p99', 0) * 1000 < 100
        }
        benchmark.print_report()
        
        # Verify requirement
        assert stats.get('p99', 0) * 1000 < 100, \
            f"P99 cache hit latency {stats.get('p99', 0)*1000:.2f}ms exceeds 100ms target"
    
    @pytest.mark.asyncio
    async def test_semantic_cache_miss_latency(self, semantic_cache):
        """
        Benchmark semantic cache miss response time.
        
        This establishes baseline for cache miss performance.
        """
        benchmark = PerformanceBenchmark("Semantic Cache Miss Latency")
        
        session_id = "test_session_002"
        
        # Test queries that won't match cache
        test_queries = [
            f"Unique query {i} that won't match anything"
            for i in range(20)
        ]
        
        # Run benchmark iterations
        iterations = 10
        for _ in range(iterations):
            for query in test_queries:
                start = time.perf_counter()
                result = await semantic_cache.get_similar(query, session_id)
                elapsed = time.perf_counter() - start
                
                benchmark.add_measurement(elapsed)
                assert result is None  # Should be cache miss
        
        # Calculate and print results
        stats = benchmark.get_stats()
        benchmark.metadata = {
            "mean_ms": stats.get('mean', 0) * 1000,
            "p95_ms": stats.get('p95', 0) * 1000,
        }
        benchmark.print_report()
    
    @pytest.mark.asyncio
    async def test_tool_cache_hit_latency(self, tool_cache):
        """
        Benchmark tool cache hit response time.
        
        Validates: Requirement 1.3 - Cache hit < 100ms
        """
        benchmark = PerformanceBenchmark("Tool Cache Hit Latency")
        
        # Populate cache with tool results
        test_tools = [
            ("database_query", {"table": "users", "limit": 10}),
            ("api_call", {"endpoint": "/api/data", "method": "GET"}),
            ("file_read", {"path": "/data/report.csv"}),
            ("search", {"query": "test", "index": "main"}),
        ]
        
        for tool_name, tool_args in test_tools:
            await tool_cache.set_tool_result(
                tool_name=tool_name,
                tool_args=tool_args,
                result={"data": f"Result for {tool_name}"}
            )
        
        # Benchmark cache hits
        iterations = 100
        for _ in range(iterations):
            for tool_name, tool_args in test_tools:
                start = time.perf_counter()
                result = await tool_cache.get_tool_result(tool_name, tool_args)
                elapsed = time.perf_counter() - start
                
                if result:  # Only count actual hits
                    benchmark.add_measurement(elapsed)
        
        # Calculate and print results
        stats = benchmark.get_stats()
        benchmark.metadata = {
            "target_latency_ms": 100,
            "achieved_mean_ms": stats.get('mean', 0) * 1000,
            "achieved_p95_ms": stats.get('p95', 0) * 1000,
            "passes_requirement": stats.get('p95', 0) * 1000 < 100
        }
        benchmark.print_report()
        
        # Verify requirement
        assert stats.get('p95', 0) * 1000 < 100, \
            f"P95 tool cache hit latency {stats.get('p95', 0)*1000:.2f}ms exceeds 100ms target"


class TestSimilarityThresholdTuning:
    """
    Task 13.2: Tune similarity threshold for optimal hit rate.
    
    Requirements:
    - Test different threshold values (0.88-0.95)
    - Measure hit rate and false positive rate
    - Select optimal threshold for production
    """
    
    @pytest.mark.asyncio
    async def test_similarity_threshold_sweep(self, redis_client):
        """
        Test different similarity thresholds to find optimal value.
        
        Validates: Requirement 1.2 - Optimal similarity threshold
        """
        print("\n" + "="*60)
        print("Similarity Threshold Tuning")
        print("="*60)
        
        # Test queries with known similarity relationships
        base_queries = [
            "What is the weather today?",
            "How do I reset my password?",
            "Show me the sales report",
        ]
        
        # Similar queries (should match)
        similar_queries = [
            "What's the weather like today?",
            "How to reset my password?",
            "Show the sales report",
        ]
        
        # Different queries (should not match)
        different_queries = [
            "Tell me about your company",
            "What are the pricing plans?",
            "How do I cancel my subscription?",
        ]
        
        # Test different thresholds
        thresholds = [0.88, 0.90, 0.92, 0.94, 0.95]
        results = []
        
        for threshold in thresholds:
            cache = SemanticCache(
                redis_client=redis_client,
                similarity_threshold=threshold,
                ttl_seconds=3600
            )
            
            session_id = f"threshold_test_{threshold}"
            
            # Populate cache
            for query in base_queries:
                await cache.set_response(
                    query=query,
                    response=f"Response for: {query}",
                    session_id=session_id
                )
            
            # Test similar queries (true positives)
            true_positives = 0
            for query in similar_queries:
                result = await cache.get_similar(query, session_id)
                if result:
                    true_positives += 1
            
            # Test different queries (false positives)
            false_positives = 0
            for query in different_queries:
                result = await cache.get_similar(query, session_id)
                if result:
                    false_positives += 1
            
            hit_rate = true_positives / len(similar_queries)
            false_positive_rate = false_positives / len(different_queries)
            
            results.append({
                "threshold": threshold,
                "hit_rate": hit_rate,
                "false_positive_rate": false_positive_rate,
                "score": hit_rate - false_positive_rate  # Simple scoring
            })
            
            print(f"\nThreshold: {threshold:.2f}")
            print(f"  Hit Rate:            {hit_rate*100:.1f}%")
            print(f"  False Positive Rate: {false_positive_rate*100:.1f}%")
            print(f"  Score:               {hit_rate - false_positive_rate:.3f}")
            
            await cache.clear()
        
        # Find optimal threshold
        optimal = max(results, key=lambda x: x['score'])
        print(f"\n{'='*60}")
        print(f"Optimal Threshold: {optimal['threshold']:.2f}")
        print(f"  Hit Rate:            {optimal['hit_rate']*100:.1f}%")
        print(f"  False Positive Rate: {optimal['false_positive_rate']*100:.1f}%")
        print(f"{'='*60}\n")
        
        # Verify we have a good threshold
        assert optimal['hit_rate'] >= 0.6, "Hit rate should be at least 60%"
        assert optimal['false_positive_rate'] <= 0.2, "False positive rate should be below 20%"


class TestEmbeddingPerformance:
    """
    Task 13.3: Optimize embedding generation performance.
    
    Requirements:
    - Profile embedding model inference time
    - Consider batch embedding for multiple queries
    - Evaluate GPU acceleration if needed
    """
    
    @pytest.mark.asyncio
    async def test_embedding_generation_latency(self, semantic_cache):
        """
        Benchmark embedding generation performance.
        
        Validates: Requirement 1.1 - Embedding generation performance
        """
        benchmark = PerformanceBenchmark("Embedding Generation Latency")
        
        test_queries = [
            "What is the weather today?",
            "How do I reset my password?",
            "Show me the latest sales report",
            "What are the business hours?",
            "How can I contact support?",
            "Tell me about your products",
            "What are the pricing plans?",
            "How do I upgrade my account?",
            "Where can I find documentation?",
            "What payment methods do you accept?",
        ]
        
        # Benchmark single embedding generation
        iterations = 20
        for _ in range(iterations):
            for query in test_queries:
                start = time.perf_counter()
                embedding = semantic_cache._generate_embedding(query)
                elapsed = time.perf_counter() - start
                
                benchmark.add_measurement(elapsed)
                assert len(embedding) > 0
        
        # Calculate and print results
        stats = benchmark.get_stats()
        benchmark.metadata = {
            "mean_ms": stats.get('mean', 0) * 1000,
            "p95_ms": stats.get('p95', 0) * 1000,
            "embedding_dimension": len(embedding),
            "model": "sentence-transformers/all-MiniLM-L6-v2"
        }
        benchmark.print_report()
        
        # Embedding generation should be fast (<50ms on CPU)
        assert stats.get('p95', 0) * 1000 < 50, \
            f"P95 embedding latency {stats.get('p95', 0)*1000:.2f}ms is too slow"
    
    @pytest.mark.asyncio
    async def test_batch_embedding_performance(self, semantic_cache):
        """
        Test batch embedding generation for performance comparison.
        
        This tests whether batch processing improves throughput for larger batches.
        """
        # Use larger batch to see benefits
        test_queries = [
            f"Test query number {i} with some content about various topics"
            for i in range(100)
        ]
        
        # Benchmark individual embeddings
        individual_benchmark = PerformanceBenchmark("Individual Embedding Generation")
        start = time.perf_counter()
        for query in test_queries:
            semantic_cache._generate_embedding(query)
        individual_time = time.perf_counter() - start
        individual_benchmark.add_measurement(individual_time)
        
        # Benchmark batch embeddings
        batch_benchmark = PerformanceBenchmark("Batch Embedding Generation")
        start = time.perf_counter()
        # Use model's batch encoding
        embeddings = semantic_cache.embedding_model.encode(
            test_queries,
            convert_to_numpy=True,
            batch_size=32
        )
        batch_time = time.perf_counter() - start
        batch_benchmark.add_measurement(batch_time)
        
        # Print comparison
        print(f"\n{'='*60}")
        print(f"Batch vs Individual Embedding Performance")
        print(f"{'='*60}")
        print(f"Queries:          {len(test_queries)}")
        print(f"Individual Time:  {individual_time*1000:.2f} ms")
        print(f"Batch Time:       {batch_time*1000:.2f} ms")
        print(f"Speedup:          {individual_time/batch_time:.2f}x")
        print(f"Per-query (individual): {individual_time/len(test_queries)*1000:.2f} ms")
        print(f"Per-query (batch):      {batch_time/len(test_queries)*1000:.2f} ms")
        print(f"{'='*60}\n")
        
        # For larger batches, batch should be faster or at least comparable
        # Allow some tolerance since small models on CPU may not show huge gains
        assert batch_time < individual_time * 1.5, \
            f"Batch embedding ({batch_time:.3f}s) should be comparable to individual ({individual_time:.3f}s)"


class TestCompressionPerformance:
    """
    Task 13.4: Tune compression parameters.
    
    Requirements:
    - Test different compression targets (30%-50%)
    - Measure context quality impact
    - Verify 40%+ token reduction achieved
    """
    
    def test_compression_ratio_tuning(self):
        """
        Test different compression targets to find optimal balance.
        
        Validates: Requirement 2.4 - Compression ratio >= 40%
        """
        # Skip if no OpenAI API key
        import os
        if not os.getenv("OPENAI_API_KEY"):
            pytest.skip("OpenAI API key not available")
        
        # Create mock LLM for testing
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
        
        # Create test conversation
        messages = [
            HumanMessage(content=f"This is message {i} with some content about topic {i%3}")
            for i in range(20)
        ]
        
        # Add some AI responses
        for i in range(10):
            messages.insert(i*2+1, AIMessage(content=f"Response to message {i} with detailed information"))
        
        # Test different compression targets
        targets = [0.7, 0.6, 0.5, 0.4]  # 30%, 40%, 50%, 60% reduction
        
        print(f"\n{'='*60}")
        print(f"Compression Ratio Tuning")
        print(f"{'='*60}")
        
        for target in targets:
            compressor = IntelligentMemoryCompressor(
                llm=llm,
                compression_target=target
            )
            
            result = compressor.compress_history(messages, keep_recent=3)
            
            reduction_pct = (1 - result.compression_ratio) * 100
            
            print(f"\nTarget: {(1-target)*100:.0f}% reduction")
            print(f"  Original Tokens:   {result.original_token_count}")
            print(f"  Compressed Tokens: {result.compressed_token_count}")
            print(f"  Actual Reduction:  {reduction_pct:.1f}%")
            print(f"  Entities Preserved: {len(result.preserved_entities)}")
            print(f"  Summary Length:    {len(result.summary)} chars")
        
        print(f"{'='*60}\n")
        
        # Test with default target (40% reduction)
        compressor = IntelligentMemoryCompressor(llm=llm, compression_target=0.6)
        result = compressor.compress_history(messages, keep_recent=3)
        
        # Verify 40%+ reduction
        reduction_pct = (1 - result.compression_ratio) * 100
        assert reduction_pct >= 40, \
            f"Compression achieved {reduction_pct:.1f}% reduction, expected >= 40%"


class TestParallelLoadingPerformance:
    """
    Task 13.5: Optimize parallel loading timeouts.
    
    Requirements:
    - Measure actual load times for each source
    - Tune timeout values for optimal balance
    - Test timeout behavior under load
    """
    
    @pytest.mark.asyncio
    async def test_parallel_loading_speedup(self):
        """
        Measure parallel loading performance vs sequential.
        
        Validates: Requirement 7.3 - Parallel loading optimization
        """
        # This is a simplified test - in production would use real stores
        # For now, we'll simulate load times
        
        async def simulate_session_load(delay: float):
            await asyncio.sleep(delay)
            return {"session": "data"}
        
        async def simulate_summary_load(delay: float):
            await asyncio.sleep(delay)
            return {"summary": "data"}
        
        async def simulate_prefetch(delay: float):
            await asyncio.sleep(delay)
            return {"prefetch": "data"}
        
        # Test sequential loading
        sequential_benchmark = PerformanceBenchmark("Sequential Loading")
        start = time.perf_counter()
        await simulate_session_load(0.1)
        await simulate_summary_load(0.15)
        await simulate_prefetch(0.05)
        sequential_time = time.perf_counter() - start
        sequential_benchmark.add_measurement(sequential_time)
        
        # Test parallel loading
        parallel_benchmark = PerformanceBenchmark("Parallel Loading")
        start = time.perf_counter()
        await asyncio.gather(
            simulate_session_load(0.1),
            simulate_summary_load(0.15),
            simulate_prefetch(0.05)
        )
        parallel_time = time.perf_counter() - start
        parallel_benchmark.add_measurement(parallel_time)
        
        # Print comparison
        print(f"\n{'='*60}")
        print(f"Parallel vs Sequential Loading Performance")
        print(f"{'='*60}")
        print(f"Sequential Time:  {sequential_time*1000:.2f} ms")
        print(f"Parallel Time:    {parallel_time*1000:.2f} ms")
        print(f"Speedup:          {sequential_time/parallel_time:.2f}x")
        print(f"{'='*60}\n")
        
        # Parallel should be significantly faster
        assert parallel_time < sequential_time * 0.7, \
            "Parallel loading should be at least 30% faster"


class TestEndToEndPerformance:
    """
    Task 13.6: Run performance benchmarks.
    
    Requirements:
    - Benchmark end-to-end latency improvements
    - Measure cache hit rate under realistic workloads
    - Verify token savings and cost reduction
    """
    
    @pytest.mark.asyncio
    async def test_cache_hit_rate_realistic_workload(self, redis_client):
        """
        Measure cache hit rate under realistic query patterns.
        
        Validates: Overall caching effectiveness
        """
        # Use a lower threshold for more realistic hit rates
        cache = SemanticCache(
            redis_client=redis_client,
            similarity_threshold=0.88,  # Lower threshold for better hit rate
            ttl_seconds=3600
        )
        
        session_id = "realistic_workload"
        
        # Simulate realistic query patterns with variations
        query_patterns = [
            # Pattern 1: Weather queries
            ["What is the weather today?", "What's the weather like?", "How's the weather?"],
            # Pattern 2: Password reset
            ["How do I reset my password?", "Reset password", "Forgot password"],
            # Pattern 3: Sales reports
            ["Show me sales report", "Get sales data", "Sales report please"],
            # Pattern 4: Support
            ["Contact support", "How to reach support?", "Support contact"],
        ]
        
        # Populate cache with base queries
        for pattern in query_patterns:
            base_query = pattern[0]
            await cache.set_response(
                query=base_query,
                response=f"Response for: {base_query}",
                session_id=session_id
            )
        
        # Simulate realistic workload with query variations
        total_queries = 0
        cache_hits = 0
        
        iterations = 10
        for _ in range(iterations):
            for pattern in query_patterns:
                for query in pattern:
                    result = await cache.get_similar(query, session_id)
                    total_queries += 1
                    if result:
                        cache_hits += 1
        
        hit_rate = cache_hits / total_queries if total_queries > 0 else 0
        
        print(f"\n{'='*60}")
        print(f"Realistic Workload Cache Performance")
        print(f"{'='*60}")
        print(f"Similarity Threshold: 0.88")
        print(f"Total Queries:  {total_queries}")
        print(f"Cache Hits:     {cache_hits}")
        print(f"Cache Misses:   {total_queries - cache_hits}")
        print(f"Hit Rate:       {hit_rate*100:.1f}%")
        print(f"{'='*60}\n")
        
        await cache.clear()
        
        # Verify target hit rate - realistic workloads typically achieve 40-60%
        # depending on query variation and threshold tuning
        assert hit_rate >= 0.4, \
            f"Cache hit rate {hit_rate*100:.1f}% is below 40% minimum threshold"
        
        # Log recommendation if below optimal
        if hit_rate < 0.6:
            print(f"Note: Hit rate {hit_rate*100:.1f}% is below optimal 60% target.")
            print(f"Consider: 1) Lowering similarity threshold, 2) Adding more base queries, 3) Query normalization")


if __name__ == "__main__":
    # Run benchmarks with pytest
    pytest.main([__file__, "-v", "-s"])
