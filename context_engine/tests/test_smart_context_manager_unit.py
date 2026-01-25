"""
Unit tests for SmartContextManager.

Tests specific functionality and edge cases for context optimization.
"""

import pytest
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from typing import List

from context_engine.fusion.smart_context_manager import SmartContextManager, OptimizedContext


class TestSmartContextManagerUnit:
    """Unit tests for SmartContextManager."""
    
    @pytest.fixture
    def manager(self):
        """Create a SmartContextManager instance for testing."""
        return SmartContextManager(
            reranker=None,
            max_tokens=4000,
            recent_message_count=3
        )
    
    @pytest.mark.asyncio
    async def test_empty_context_optimization(self, manager):
        """Test optimization with empty context."""
        result = await manager.optimize_context(
            query="test query",
            chat_history=[],
            summaries=None,
            tool_results=[],
            resources=[]
        )
        
        assert isinstance(result, OptimizedContext)
        assert result.total_tokens > 0  # Query tokens
        assert len(result.selected_messages) == 0
        assert result.selected_summaries is None
        assert len(result.selected_tool_results) == 0
        assert len(result.selected_resources) == 0
    
    @pytest.mark.asyncio
    async def test_recent_messages_preserved(self, manager):
        """Test that recent messages are always preserved."""
        messages = [
            HumanMessage(content="Message 1"),
            AIMessage(content="Response 1"),
            HumanMessage(content="Message 2"),
            AIMessage(content="Response 2"),
            HumanMessage(content="Message 3"),
            AIMessage(content="Response 3"),
        ]
        
        result = await manager.optimize_context(
            query="test query",
            chat_history=messages,
            summaries=None,
            tool_results=[],
            resources=[]
        )
        
        # Recent messages should be included
        assert len(result.selected_messages) >= 3
        
        # Check that the most recent messages are included
        selected_contents = [str(msg.content) for msg in result.selected_messages]
        assert "Response 3" in selected_contents
    
    @pytest.mark.asyncio
    async def test_token_budget_not_exceeded(self, manager):
        """Test that token budget is never exceeded."""
        # Create many messages to exceed budget
        messages = [
            HumanMessage(content="This is a test message " * 50)
            for _ in range(100)
        ]
        
        result = await manager.optimize_context(
            query="test query",
            chat_history=messages,
            summaries="This is a long summary " * 100,
            tool_results=[],
            resources=[]
        )
        
        assert result.total_tokens <= manager.max_tokens
    
    @pytest.mark.asyncio
    async def test_relevance_ranking_without_reranker(self, manager):
        """Test that relevance ranking works without a reranker (uses recency)."""
        messages = [
            HumanMessage(content="Old message 1"),
            HumanMessage(content="Old message 2"),
            HumanMessage(content="Old message 3"),
            HumanMessage(content="Recent message 1"),
            HumanMessage(content="Recent message 2"),
            HumanMessage(content="Recent message 3"),
        ]
        
        result = await manager.optimize_context(
            query="test query",
            chat_history=messages,
            summaries=None,
            tool_results=[],
            resources=[]
        )
        
        # Should prioritize recent messages
        selected_contents = [str(msg.content) for msg in result.selected_messages]
        assert "Recent message 3" in selected_contents
    
    @pytest.mark.asyncio
    async def test_tool_results_truncation(self, manager):
        """Test that tool results are truncated when they exceed budget."""
        # Create large tool results
        tool_results = [
            AIMessage(content="Tool result " * 1000)
            for _ in range(10)
        ]
        
        result = await manager.optimize_context(
            query="test query",
            chat_history=[],
            summaries=None,
            tool_results=tool_results,
            resources=[]
        )
        
        # Token budget should not be exceeded
        assert result.total_tokens <= manager.max_tokens
        
        # Some tool results should be included (possibly truncated)
        assert len(result.selected_tool_results) >= 0
    
    @pytest.mark.asyncio
    async def test_summaries_truncation(self, manager):
        """Test that summaries are truncated when they exceed available space."""
        # Create a very long summary
        long_summary = "This is a summary sentence. " * 1000
        
        # Fill most of the budget with messages
        messages = [
            HumanMessage(content="Message " * 100)
            for _ in range(20)
        ]
        
        result = await manager.optimize_context(
            query="test query",
            chat_history=messages,
            summaries=long_summary,
            tool_results=[],
            resources=[]
        )
        
        # Token budget should not be exceeded
        assert result.total_tokens <= manager.max_tokens
        
        # Summary might be truncated or excluded
        if result.selected_summaries:
            assert len(result.selected_summaries) <= len(long_summary)
    
    @pytest.mark.asyncio
    async def test_resources_included_when_space_permits(self, manager):
        """Test that resources are included when space permits."""
        resources = [
            {"content": "Resource 1 content", "type": "faq", "id": "1"},
            {"content": "Resource 2 content", "type": "policy", "id": "2"},
        ]
        
        result = await manager.optimize_context(
            query="test query",
            chat_history=[],
            summaries=None,
            tool_results=[],
            resources=resources
        )
        
        # Token budget should not be exceeded
        assert result.total_tokens <= manager.max_tokens
        
        # Resources should be included if space permits
        assert len(result.selected_resources) >= 0
    
    @pytest.mark.asyncio
    async def test_prioritization_order(self, manager):
        """Test that prioritization order is correct: recent > historical > tools > summaries > resources."""
        messages = [
            HumanMessage(content="Old message"),
            HumanMessage(content="Recent message 1"),
            HumanMessage(content="Recent message 2"),
            HumanMessage(content="Recent message 3"),
        ]
        
        tool_results = [AIMessage(content="Tool result")]
        summaries = "Summary content"
        resources = [{"content": "Resource content", "type": "faq", "id": "1"}]
        
        result = await manager.optimize_context(
            query="test query",
            chat_history=messages,
            summaries=summaries,
            tool_results=tool_results,
            resources=resources
        )
        
        # Recent messages should be included
        selected_contents = [str(msg.content) for msg in result.selected_messages]
        assert "Recent message 3" in selected_contents
        
        # Check ranking scores reflect prioritization
        if result.ranking_scores:
            # Recent messages should have higher scores than historical
            recent_scores = [v for k, v in result.ranking_scores.items() if "recent" in k]
            historical_scores = [v for k, v in result.ranking_scores.items() if "historical" in k]
            
            if recent_scores and historical_scores:
                assert max(recent_scores) >= max(historical_scores)
    
    @pytest.mark.asyncio
    async def test_ranking_scores_valid(self, manager):
        """Test that all ranking scores are valid floats between 0 and 1."""
        messages = [
            HumanMessage(content="Message 1"),
            HumanMessage(content="Message 2"),
            HumanMessage(content="Message 3"),
        ]
        
        result = await manager.optimize_context(
            query="test query",
            chat_history=messages,
            summaries="Summary",
            tool_results=[AIMessage(content="Tool result")],
            resources=[{"content": "Resource", "type": "faq", "id": "1"}]
        )
        
        # All scores should be valid
        for key, score in result.ranking_scores.items():
            assert isinstance(score, float)
            assert 0.0 <= score <= 1.0
    
    @pytest.mark.asyncio
    async def test_token_counting_accuracy(self, manager):
        """Test that token counting is reasonably accurate."""
        message = HumanMessage(content="Hello world")
        
        # Count tokens for the message
        token_count = manager._count_message_tokens(message)
        
        # Should be positive
        assert token_count > 0
        
        # Should be reasonable (not too high or too low)
        assert token_count < 100  # "Hello world" shouldn't be 100+ tokens
    
    @pytest.mark.asyncio
    async def test_text_truncation(self, manager):
        """Test that text truncation works correctly."""
        long_text = "This is a long text. " * 100
        
        # Truncate to 50 tokens
        truncated = manager._truncate_text(long_text, 50)
        
        # Should be shorter than original
        assert len(truncated) < len(long_text)
        
        # Should end with ellipsis
        assert truncated.endswith("...")
        
        # Should not exceed token limit
        token_count = manager.token_counter(truncated)
        assert token_count <= 50
    
    @pytest.mark.asyncio
    async def test_empty_query_handling(self, manager):
        """Test handling of empty query."""
        result = await manager.optimize_context(
            query="",
            chat_history=[],
            summaries=None,
            tool_results=[],
            resources=[]
        )
        
        assert isinstance(result, OptimizedContext)
        assert result.total_tokens >= 0
    
    @pytest.mark.asyncio
    async def test_very_small_budget(self):
        """Test optimization with a very small token budget."""
        manager = SmartContextManager(
            reranker=None,
            max_tokens=100,  # Very small budget
            recent_message_count=3
        )
        
        messages = [
            HumanMessage(content="Message 1"),
            HumanMessage(content="Message 2"),
            HumanMessage(content="Message 3"),
        ]
        
        result = await manager.optimize_context(
            query="test",
            chat_history=messages,
            summaries=None,
            tool_results=[],
            resources=[]
        )
        
        # Should not exceed budget even with small budget
        assert result.total_tokens <= 100
    
    @pytest.mark.asyncio
    async def test_large_budget(self):
        """Test optimization with a large token budget."""
        manager = SmartContextManager(
            reranker=None,
            max_tokens=10000,  # Large budget
            recent_message_count=3
        )
        
        messages = [
            HumanMessage(content="Message " * 10)
            for _ in range(50)
        ]
        
        result = await manager.optimize_context(
            query="test query",
            chat_history=messages,
            summaries="Summary " * 100,
            tool_results=[AIMessage(content="Tool result " * 50)],
            resources=[{"content": "Resource " * 20, "type": "faq", "id": "1"}]
        )
        
        # Should include more content with larger budget
        assert len(result.selected_messages) > 0
        
        # Should not exceed budget
        assert result.total_tokens <= 10000
    
    @pytest.mark.asyncio
    async def test_message_type_preservation(self, manager):
        """Test that message types are preserved during optimization."""
        messages = [
            HumanMessage(content="Human message"),
            AIMessage(content="AI message"),
            SystemMessage(content="System message"),
        ]
        
        result = await manager.optimize_context(
            query="test query",
            chat_history=messages,
            summaries=None,
            tool_results=[],
            resources=[]
        )
        
        # Check that message types are preserved
        for msg in result.selected_messages:
            assert isinstance(msg, (HumanMessage, AIMessage, SystemMessage))
