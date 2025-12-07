"""
Unit tests for StreamingResponseHandler.

These tests verify the core functionality of streaming response generation,
chunk collection, error handling, and client disconnect scenarios.
"""

import pytest
from unittest.mock import Mock, AsyncMock
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI

from context_engine.fusion.streaming_handler import StreamingResponseHandler


class TestStreamingResponseHandler:
    """Unit tests for StreamingResponseHandler core functionality."""
    
    @pytest.fixture
    def mock_llm(self):
        """Create a mock LLM for testing."""
        llm = Mock(spec=ChatOpenAI)
        return llm
    
    @pytest.mark.asyncio
    async def test_stream_response_yields_chunks(self, mock_llm):
        """
        Test that stream_response yields chunks as they're generated.
        
        Validates: Requirements 4.1, 4.2
        """
        # Setup mock chunks
        chunks = ["Hello", " ", "world", "!"]
        mock_chunks = []
        for text in chunks:
            chunk = Mock()
            chunk.content = text
            mock_chunks.append(chunk)
        
        # Mock astream to yield chunks
        async def mock_astream(messages, config=None):
            for chunk in mock_chunks:
                yield chunk
        
        mock_llm.astream = mock_astream
        
        # Create handler and stream
        handler = StreamingResponseHandler(mock_llm)
        messages = [HumanMessage(content="test")]
        
        # Collect yielded chunks
        yielded = []
        async for chunk in handler.stream_response(messages):
            yielded.append(chunk)
        
        # Verify chunks were yielded correctly
        assert yielded == chunks
        assert len(yielded) == 4
    
    @pytest.mark.asyncio
    async def test_get_collected_response_returns_full_text(self, mock_llm):
        """
        Test that get_collected_response returns the complete response.
        
        Validates: Requirements 4.4
        """
        # Setup mock response
        full_response = "This is a complete response from the LLM."
        chunk = Mock()
        chunk.content = full_response
        
        # Mock astream
        async def mock_astream(messages, config=None):
            yield chunk
        
        mock_llm.astream = mock_astream
        
        # Create handler and stream
        handler = StreamingResponseHandler(mock_llm)
        messages = [HumanMessage(content="test")]
        
        # Stream response
        async for _ in handler.stream_response(messages):
            pass
        
        # Verify collected response
        collected = handler.get_collected_response()
        assert collected == full_response
    
    @pytest.mark.asyncio
    async def test_stream_response_handles_empty_chunks(self, mock_llm):
        """
        Test that empty chunks are handled correctly.
        
        Validates: Requirements 4.2
        """
        # Setup chunks with empty ones
        chunks = [
            Mock(content=""),
            Mock(content="Hello"),
            Mock(content=""),
            Mock(content=" world"),
            Mock(content=""),
        ]
        
        # Mock astream
        async def mock_astream(messages, config=None):
            for chunk in chunks:
                yield chunk
        
        mock_llm.astream = mock_astream
        
        # Create handler and stream
        handler = StreamingResponseHandler(mock_llm)
        messages = [HumanMessage(content="test")]
        
        # Collect non-empty chunks
        yielded = []
        async for chunk in handler.stream_response(messages):
            yielded.append(chunk)
        
        # Verify only non-empty chunks were yielded
        assert yielded == ["Hello", " world"]
        
        # Verify collected response
        assert handler.get_collected_response() == "Hello world"
    
    @pytest.mark.asyncio
    async def test_collect_full_response_utility(self, mock_llm):
        """
        Test the collect_full_response utility method.
        
        Validates: Requirements 4.4
        """
        # Setup mock response
        response_text = "Complete response text"
        chunk = Mock()
        chunk.content = response_text
        
        # Mock astream
        async def mock_astream(messages, config=None):
            yield chunk
        
        mock_llm.astream = mock_astream
        
        # Create handler
        handler = StreamingResponseHandler(mock_llm)
        messages = [HumanMessage(content="test")]
        
        # Use collect_full_response
        stream = handler.stream_response(messages)
        full_response = await handler.collect_full_response(stream)
        
        # Verify
        assert full_response == response_text
    
    @pytest.mark.asyncio
    async def test_reset_clears_collected_chunks(self, mock_llm):
        """
        Test that reset() clears the collected chunks.
        
        Validates: Requirements 4.2
        """
        # Setup mock response
        chunk = Mock()
        chunk.content = "First response"
        
        # Mock astream
        async def mock_astream(messages, config=None):
            yield chunk
        
        mock_llm.astream = mock_astream
        
        # Create handler and stream
        handler = StreamingResponseHandler(mock_llm)
        messages = [HumanMessage(content="test")]
        
        # First stream
        async for _ in handler.stream_response(messages):
            pass
        
        assert handler.get_collected_response() == "First response"
        
        # Reset
        handler.reset()
        
        # Verify cleared
        assert handler.get_collected_response() == ""


class TestStreamingErrorHandling:
    """Unit tests for streaming error handling."""
    
    @pytest.fixture
    def mock_llm(self):
        """Create a mock LLM for testing."""
        llm = Mock(spec=ChatOpenAI)
        return llm
    
    @pytest.mark.asyncio
    async def test_stream_error_propagates(self, mock_llm):
        """
        Test that streaming errors are propagated correctly.
        
        Validates: Requirements 4.3
        """
        # Mock astream to raise error
        async def mock_astream(messages, config=None):
            yield Mock(content="Partial")
            raise RuntimeError("Streaming failed")
        
        mock_llm.astream = mock_astream
        
        # Create handler
        handler = StreamingResponseHandler(mock_llm)
        messages = [HumanMessage(content="test")]
        
        # Verify error is raised
        with pytest.raises(RuntimeError, match="Streaming failed"):
            async for _ in handler.stream_response(messages):
                pass
    
    @pytest.mark.asyncio
    async def test_partial_response_collected_on_error(self, mock_llm):
        """
        Test that partial response is collected before error.
        
        Validates: Requirements 4.3
        """
        # Mock astream to fail after partial response
        async def mock_astream(messages, config=None):
            yield Mock(content="Partial ")
            yield Mock(content="response")
            raise RuntimeError("Error occurred")
        
        mock_llm.astream = mock_astream
        
        # Create handler
        handler = StreamingResponseHandler(mock_llm)
        messages = [HumanMessage(content="test")]
        
        # Try to stream
        try:
            async for _ in handler.stream_response(messages):
                pass
        except RuntimeError:
            pass
        
        # Verify partial response was collected
        assert handler.get_collected_response() == "Partial response"
    
    @pytest.mark.asyncio
    async def test_client_disconnect_handling(self, mock_llm):
        """
        Test that client disconnect (GeneratorExit) is handled.
        
        Validates: Requirements 4.5
        """
        # Mock astream
        async def mock_astream(messages, config=None):
            yield Mock(content="Start")
            yield Mock(content=" of response")
            # Client disconnect would happen here
        
        mock_llm.astream = mock_astream
        
        # Create handler
        handler = StreamingResponseHandler(mock_llm)
        messages = [HumanMessage(content="test")]
        
        # Simulate client disconnect by breaking early
        collected = []
        async for chunk in handler.stream_response(messages):
            collected.append(chunk)
            if len(collected) == 1:
                break  # Simulate disconnect
        
        # Verify partial collection - only chunks yielded before disconnect
        assert collected == ["Start"]
        # Handler only collects what was yielded before disconnect
        assert handler.get_collected_response() == "Start"


class TestStreamingConfiguration:
    """Unit tests for streaming configuration options."""
    
    @pytest.fixture
    def mock_llm(self):
        """Create a mock LLM for testing."""
        llm = Mock(spec=ChatOpenAI)
        return llm
    
    def test_handler_initialization_with_chunk_size(self, mock_llm):
        """
        Test that handler can be initialized with custom chunk size.
        
        Validates: Requirements 4.2
        """
        handler = StreamingResponseHandler(mock_llm, chunk_size=100)
        assert handler.chunk_size == 100
        assert handler.llm == mock_llm
    
    def test_handler_default_chunk_size(self, mock_llm):
        """
        Test that handler uses default chunk size when not specified.
        
        Validates: Requirements 4.2
        """
        handler = StreamingResponseHandler(mock_llm)
        assert handler.chunk_size == 50  # Default value
    
    @pytest.mark.asyncio
    async def test_stream_with_langchain_config(self, mock_llm):
        """
        Test that LangChain config is passed through to LLM.
        
        Validates: Requirements 4.1
        """
        # Track config passed to astream
        received_config = None
        
        async def mock_astream(messages, config=None):
            nonlocal received_config
            received_config = config
            yield Mock(content="Response")
        
        mock_llm.astream = mock_astream
        
        # Create handler and stream with config
        handler = StreamingResponseHandler(mock_llm)
        messages = [HumanMessage(content="test")]
        config = {"temperature": 0.7, "max_tokens": 100}
        
        async for _ in handler.stream_response(messages, config=config):
            pass
        
        # Verify config was passed
        assert received_config == config
