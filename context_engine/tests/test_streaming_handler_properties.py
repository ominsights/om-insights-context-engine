"""
Property-based tests for StreamingResponseHandler.

These tests verify that streaming maintains completeness and correctness
across a wide range of inputs and scenarios.
"""

import pytest
from hypothesis import given, settings, strategies as st, HealthCheck
from unittest.mock import Mock, AsyncMock
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI

from context_engine.fusion.streaming_handler import StreamingResponseHandler


class TestStreamingCompletenessProperty:
    """
    Property tests for streaming response completeness.
    
    **Feature: intelligent-caching-optimization, Property 7: Streaming maintains completeness**
    **Validates: Requirements 4.4**
    
    These tests verify that for any response, the concatenation of all streamed
    chunks equals the full response that would be generated in non-streaming mode.
    """
    
    @pytest.fixture
    def mock_llm(self):
        """Create a mock LLM for testing."""
        llm = Mock(spec=ChatOpenAI)
        return llm
    
    @given(
        response_text=st.text(min_size=10, max_size=1000),
        chunk_count=st.integers(min_value=1, max_value=50)
    )
    @settings(
        max_examples=100,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture]
    )
    @pytest.mark.asyncio
    async def test_streaming_completeness_property(
        self,
        mock_llm,
        response_text,
        chunk_count
    ):
        """
        Property: For any response text, streaming should produce the same
        complete text as non-streaming mode.
        
        **Feature: intelligent-caching-optimization, Property 7: Streaming maintains completeness**
        **Validates: Requirements 4.4**
        
        This test verifies that:
        1. All chunks from streaming can be concatenated
        2. The concatenated result equals the original response
        3. No data is lost or corrupted during streaming
        """
        # Split response into chunks
        chunk_size = max(1, len(response_text) // chunk_count)
        chunks = [
            response_text[i:i + chunk_size]
            for i in range(0, len(response_text), chunk_size)
        ]
        
        # Create mock chunks with content attribute
        mock_chunks = []
        for chunk_text in chunks:
            mock_chunk = Mock()
            mock_chunk.content = chunk_text
            mock_chunks.append(mock_chunk)
        
        # Mock the astream method to return chunks
        async def mock_astream(messages, config=None):
            for chunk in mock_chunks:
                yield chunk
        
        mock_llm.astream = mock_astream
        
        # Create handler and stream response
        handler = StreamingResponseHandler(mock_llm)
        messages = [HumanMessage(content="test query")]
        
        # Collect streamed chunks
        streamed_chunks = []
        async for chunk in handler.stream_response(messages):
            streamed_chunks.append(chunk)
        
        # Get collected response from handler
        collected_response = handler.get_collected_response()
        
        # Property: Concatenated chunks should equal original response
        concatenated = "".join(streamed_chunks)
        assert concatenated == response_text, \
            f"Streamed chunks don't match original. Expected: {response_text[:50]}..., Got: {concatenated[:50]}..."
        
        # Property: Handler's collected response should match
        assert collected_response == response_text, \
            f"Collected response doesn't match original. Expected: {response_text[:50]}..., Got: {collected_response[:50]}..."
        
        # Property: Number of chunks should match
        assert len(streamed_chunks) == len(chunks), \
            f"Chunk count mismatch. Expected: {len(chunks)}, Got: {len(streamed_chunks)}"
    
    @given(
        messages=st.lists(
            st.one_of(
                st.builds(HumanMessage, content=st.text(min_size=5, max_size=100)),
                st.builds(AIMessage, content=st.text(min_size=5, max_size=100))
            ),
            min_size=1,
            max_size=10
        ),
        response_text=st.text(min_size=20, max_size=500)
    )
    @settings(
        max_examples=100,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture]
    )
    @pytest.mark.asyncio
    async def test_streaming_preserves_content_with_various_inputs(
        self,
        mock_llm,
        messages,
        response_text
    ):
        """
        Property: Streaming should preserve complete content regardless of
        input message structure.
        
        **Feature: intelligent-caching-optimization, Property 7: Streaming maintains completeness**
        **Validates: Requirements 4.4**
        
        This test verifies that streaming works correctly with various
        message histories and always preserves the complete response.
        """
        # Create single mock chunk with full response
        mock_chunk = Mock()
        mock_chunk.content = response_text
        
        # Mock the astream method
        async def mock_astream(msgs, config=None):
            yield mock_chunk
        
        mock_llm.astream = mock_astream
        
        # Create handler and stream response
        handler = StreamingResponseHandler(mock_llm)
        
        # Collect streamed response
        streamed_text = ""
        async for chunk in handler.stream_response(messages):
            streamed_text += chunk
        
        # Property: Streamed text should equal original response
        assert streamed_text == response_text, \
            "Streaming failed to preserve complete content"
        
        # Property: Collected response should match
        assert handler.get_collected_response() == response_text, \
            "Collected response doesn't match original"
    
    @given(
        response_text=st.text(min_size=50, max_size=500),
        empty_chunks=st.integers(min_value=0, max_value=5)
    )
    @settings(
        max_examples=100,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture]
    )
    @pytest.mark.asyncio
    async def test_streaming_handles_empty_chunks(
        self,
        mock_llm,
        response_text,
        empty_chunks
    ):
        """
        Property: Streaming should handle empty chunks correctly and still
        produce the complete response.
        
        **Feature: intelligent-caching-optimization, Property 7: Streaming maintains completeness**
        **Validates: Requirements 4.4**
        
        This test verifies that empty chunks (which can occur in real streaming)
        don't affect the completeness of the final response.
        """
        # Create chunks with some empty ones interspersed
        chunks = []
        
        # Add some empty chunks at the start
        for _ in range(empty_chunks):
            mock_chunk = Mock()
            mock_chunk.content = ""
            chunks.append(mock_chunk)
        
        # Add the actual content
        mock_chunk = Mock()
        mock_chunk.content = response_text
        chunks.append(mock_chunk)
        
        # Mock the astream method
        async def mock_astream(messages, config=None):
            for chunk in chunks:
                yield chunk
        
        mock_llm.astream = mock_astream
        
        # Create handler and stream response
        handler = StreamingResponseHandler(mock_llm)
        messages = [HumanMessage(content="test")]
        
        # Collect streamed response
        streamed_text = ""
        async for chunk in handler.stream_response(messages):
            streamed_text += chunk
        
        # Property: Final response should equal original (empty chunks ignored)
        assert streamed_text == response_text, \
            "Empty chunks affected response completeness"
        
        # Property: Collected response should match
        assert handler.get_collected_response() == response_text, \
            "Collected response affected by empty chunks"


class TestStreamingErrorHandling:
    """
    Property tests for streaming error handling and recovery.
    """
    
    @pytest.fixture
    def mock_llm(self):
        """Create a mock LLM for testing."""
        llm = Mock(spec=ChatOpenAI)
        return llm
    
    @given(
        partial_response=st.text(min_size=10, max_size=200)
    )
    @settings(
        max_examples=50,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture]
    )
    @pytest.mark.asyncio
    async def test_streaming_collects_partial_on_error(
        self,
        mock_llm,
        partial_response
    ):
        """
        Property: When streaming fails mid-response, the handler should
        have collected all chunks received before the error.
        
        This ensures partial responses can be logged or used for debugging.
        """
        # Create chunks that will fail partway through
        chunk1 = Mock()
        chunk1.content = partial_response[:len(partial_response)//2]
        
        chunk2 = Mock()
        chunk2.content = partial_response[len(partial_response)//2:]
        
        # Mock astream to fail after first chunk
        async def mock_astream(messages, config=None):
            yield chunk1
            raise RuntimeError("Simulated streaming error")
        
        mock_llm.astream = mock_astream
        
        # Create handler
        handler = StreamingResponseHandler(mock_llm)
        messages = [HumanMessage(content="test")]
        
        # Try to stream and expect error
        collected_before_error = ""
        with pytest.raises(RuntimeError):
            async for chunk in handler.stream_response(messages):
                collected_before_error += chunk
        
        # Property: Should have collected the partial response
        assert collected_before_error == chunk1.content, \
            "Failed to collect chunks before error"
        
        # Property: Handler should have the partial response
        assert handler.get_collected_response() == chunk1.content, \
            "Handler didn't preserve partial response on error"
