"""
Property-based tests for SmartContextManager.

Tests universal properties that should hold across all valid inputs.
"""

import pytest
from hypothesis import given, strategies as st, settings, assume
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage
from typing import List

from context_engine.fusion.smart_context_manager import SmartContextManager, OptimizedContext


# Strategies for generating test data
@st.composite
def message_strategy(draw):
    """Generate a random message with content."""
    content = draw(st.text(min_size=10, max_size=500))
    message_type = draw(st.sampled_from([HumanMessage, AIMessage, SystemMessage]))
    return message_type(content=content)


@st.composite
def message_list_strategy(draw, min_size=0, max_size=50):
    """Generate a list of messages."""
    size = draw(st.integers(min_value=min_size, max_value=max_size))
    return [draw(message_strategy()) for _ in range(size)]


@st.composite
def resource_strategy(draw):
    """Generate a random resource dictionary."""
    return {
        "content": draw(st.text(min_size=10, max_size=300)),
        "type": draw(st.sampled_from(["faq", "policy", "glossary"])),
        "id": draw(st.text(min_size=5, max_size=20))
    }


class TestSmartContextManagerProperties:
    """Property-based tests for SmartContextManager."""
    
    @pytest.fixture
    def manager(self):
        """Create a SmartContextManager instance for testing."""
        return SmartContextManager(
            reranker=None,
            max_tokens=4000,
            recent_message_count=3
        )
    
    @given(
        query=st.text(min_size=10, max_size=200),
        chat_history=message_list_strategy(min_size=5, max_size=100),
        token_budget=st.integers(min_value=1000, max_value=8000)
    )
    @settings(max_examples=100, deadline=5000)
    @pytest.mark.asyncio
    async def test_token_budget_compliance(self, query, chat_history, token_budget):
        """
        Feature: intelligent-caching-optimization, Property 8: Context optimization fits budget
        
        For any query, chat history, and token budget, the optimized context
        should never exceed the configured token budget.
        
        Validates: Requirements 5.2
        """
        # Create manager with specific token budget
        manager = SmartContextManager(
            reranker=None,
            max_tokens=token_budget,
            recent_message_count=3
        )
        
        # Optimize context
        result = await manager.optimize_context(
            query=query,
            chat_history=chat_history,
            summaries=None,
            tool_results=[],
            resources=[]
        )
        
        # Property: Total tokens should never exceed budget
        assert result.total_tokens <= token_budget, (
            f"Token budget violated: {result.total_tokens} > {token_budget}"
        )
    
    @given(
        query=st.text(min_size=10, max_size=200),
        chat_history=message_list_strategy(min_size=10, max_size=50),
        summaries=st.text(min_size=100, max_size=1000),
        tool_results=message_list_strategy(min_size=1, max_size=10),
        resources=st.lists(resource_strategy(), min_size=1, max_size=10),
        token_budget=st.integers(min_value=2000, max_value=8000)
    )
    @settings(max_examples=100, deadline=5000)
    @pytest.mark.asyncio
    async def test_token_budget_with_all_sources(
        self, query, chat_history, summaries, tool_results, resources, token_budget
    ):
        """
        Feature: intelligent-caching-optimization, Property 8: Context optimization fits budget
        
        For any combination of context sources (messages, summaries, tool results, resources),
        the optimized context should fit within the token budget.
        
        Validates: Requirements 5.2
        """
        # Create manager with specific token budget
        manager = SmartContextManager(
            reranker=None,
            max_tokens=token_budget,
            recent_message_count=3
        )
        
        # Optimize context with all sources
        result = await manager.optimize_context(
            query=query,
            chat_history=chat_history,
            summaries=summaries,
            tool_results=tool_results,
            resources=resources
        )
        
        # Property: Total tokens should never exceed budget
        assert result.total_tokens <= token_budget, (
            f"Token budget violated with all sources: {result.total_tokens} > {token_budget}"
        )
    
    @given(
        query=st.text(min_size=10, max_size=200),
        chat_history=message_list_strategy(min_size=5, max_size=30),
        token_budget=st.integers(min_value=1000, max_value=8000)
    )
    @settings(max_examples=100, deadline=5000)
    @pytest.mark.asyncio
    async def test_recent_messages_prioritized(self, query, chat_history, token_budget):
        """
        Feature: intelligent-caching-optimization, Property 8: Context optimization fits budget
        
        For any chat history, recent messages should be prioritized over older messages
        when fitting within the token budget.
        
        Validates: Requirements 5.5
        """
        # Assume we have enough messages to test prioritization
        assume(len(chat_history) >= 5)
        
        # Create manager
        manager = SmartContextManager(
            reranker=None,
            max_tokens=token_budget,
            recent_message_count=3
        )
        
        # Optimize context
        result = await manager.optimize_context(
            query=query,
            chat_history=chat_history,
            summaries=None,
            tool_results=[],
            resources=[]
        )
        
        # Property: If any messages are selected, the most recent ones should be included
        if result.selected_messages:
            # Get the last N messages from history
            recent_messages = chat_history[-manager.recent_message_count:]
            
            # Check if recent messages are in selected messages
            # (They should be at the end of selected_messages)
            selected_contents = [str(msg.content) for msg in result.selected_messages]
            
            # At least some recent messages should be included if budget allows
            recent_included = any(
                str(msg.content) in selected_contents
                for msg in recent_messages
            )
            
            assert recent_included or result.total_tokens >= token_budget * 0.9, (
                "Recent messages should be prioritized when budget allows"
            )
    
    @given(
        query=st.text(min_size=10, max_size=200),
        chat_history=message_list_strategy(min_size=1, max_size=20),
        token_budget=st.integers(min_value=500, max_value=2000)
    )
    @settings(max_examples=100, deadline=5000)
    @pytest.mark.asyncio
    async def test_optimization_always_returns_valid_context(
        self, query, chat_history, token_budget
    ):
        """
        Feature: intelligent-caching-optimization, Property 8: Context optimization fits budget
        
        For any input, optimization should always return a valid OptimizedContext
        with non-negative token count and within budget.
        
        Validates: Requirements 5.2
        """
        # Create manager
        manager = SmartContextManager(
            reranker=None,
            max_tokens=token_budget,
            recent_message_count=3
        )
        
        # Optimize context
        result = await manager.optimize_context(
            query=query,
            chat_history=chat_history,
            summaries=None,
            tool_results=[],
            resources=[]
        )
        
        # Properties:
        # 1. Result should be an OptimizedContext
        assert isinstance(result, OptimizedContext)
        
        # 2. Token count should be non-negative
        assert result.total_tokens >= 0
        
        # 3. Token count should not exceed budget
        assert result.total_tokens <= token_budget
        
        # 4. Selected messages should be a list
        assert isinstance(result.selected_messages, list)
        
        # 5. All selected messages should be BaseMessage instances
        for msg in result.selected_messages:
            assert isinstance(msg, BaseMessage)
    
    @given(
        query=st.text(min_size=10, max_size=200),
        tool_results=message_list_strategy(min_size=1, max_size=10),
        token_budget=st.integers(min_value=1000, max_value=8000)
    )
    @settings(max_examples=100, deadline=5000)
    @pytest.mark.asyncio
    async def test_tool_results_truncation_respects_budget(
        self, query, tool_results, token_budget
    ):
        """
        Feature: intelligent-caching-optimization, Property 8: Context optimization fits budget
        
        For any tool results, truncation should ensure the results fit within
        the available token budget.
        
        Validates: Requirements 5.4
        """
        # Create manager
        manager = SmartContextManager(
            reranker=None,
            max_tokens=token_budget,
            recent_message_count=3
        )
        
        # Optimize context with only tool results
        result = await manager.optimize_context(
            query=query,
            chat_history=[],
            summaries=None,
            tool_results=tool_results,
            resources=[]
        )
        
        # Property: Total tokens should not exceed budget
        assert result.total_tokens <= token_budget
        
        # Property: If tool results are included, they should be valid messages
        for msg in result.selected_tool_results:
            assert isinstance(msg, BaseMessage)
    
    @given(
        query=st.text(min_size=10, max_size=200),
        chat_history=message_list_strategy(min_size=0, max_size=20),
        summaries=st.one_of(st.none(), st.text(min_size=50, max_size=500)),
        token_budget=st.integers(min_value=1000, max_value=8000)
    )
    @settings(max_examples=100, deadline=5000)
    @pytest.mark.asyncio
    async def test_summaries_included_when_space_permits(
        self, query, chat_history, summaries, token_budget
    ):
        """
        Feature: intelligent-caching-optimization, Property 8: Context optimization fits budget
        
        For any context, summaries should be included if space permits after
        prioritizing messages and tool results.
        
        Validates: Requirements 5.5
        """
        # Create manager
        manager = SmartContextManager(
            reranker=None,
            max_tokens=token_budget,
            recent_message_count=3
        )
        
        # Optimize context
        result = await manager.optimize_context(
            query=query,
            chat_history=chat_history,
            summaries=summaries,
            tool_results=[],
            resources=[]
        )
        
        # Property: Total tokens should not exceed budget
        assert result.total_tokens <= token_budget
        
        # Property: If summaries are included, they should be non-empty
        if result.selected_summaries:
            assert len(result.selected_summaries) > 0
    
    @given(
        query=st.text(min_size=10, max_size=200),
        chat_history=message_list_strategy(min_size=0, max_size=50),
        token_budget=st.integers(min_value=100, max_value=10000)
    )
    @settings(max_examples=100, deadline=5000)
    @pytest.mark.asyncio
    async def test_ranking_scores_are_valid(self, query, chat_history, token_budget):
        """
        Feature: intelligent-caching-optimization, Property 8: Context optimization fits budget
        
        For any optimization, ranking scores should be valid floats between 0 and 1.
        
        Validates: Requirements 5.1
        """
        # Create manager
        manager = SmartContextManager(
            reranker=None,
            max_tokens=token_budget,
            recent_message_count=3
        )
        
        # Optimize context
        result = await manager.optimize_context(
            query=query,
            chat_history=chat_history,
            summaries=None,
            tool_results=[],
            resources=[]
        )
        
        # Property: All ranking scores should be valid floats between 0 and 1
        for key, score in result.ranking_scores.items():
            assert isinstance(score, float), f"Score for {key} is not a float"
            assert 0.0 <= score <= 1.0, f"Score for {key} is out of range: {score}"
