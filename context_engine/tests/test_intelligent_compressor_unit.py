"""
Unit tests for IntelligentMemoryCompressor.

These tests verify specific functionality and edge cases for the memory compressor.
"""

import pytest
from unittest.mock import Mock
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from context_engine.memory.intelligent_compressor import IntelligentMemoryCompressor


class TestEntityExtraction:
    """Test entity extraction accuracy."""
    
    @pytest.fixture
    def compressor(self):
        """Create a compressor with mock LLM."""
        mock_llm = Mock(spec=ChatOpenAI)
        return IntelligentMemoryCompressor(llm=mock_llm)
    
    def test_extract_capitalized_words(self, compressor):
        """Test extraction of capitalized words (potential proper nouns)."""
        messages = [
            HumanMessage(content="I met John Smith in New York yesterday."),
            AIMessage(content="That's great! How was your meeting with Sarah?")
        ]
        
        entities = compressor._extract_entities(messages)
        
        # Should extract capitalized words
        assert "John" in entities
        assert "Smith" in entities
        assert "New" in entities
        assert "York" in entities
        assert "Sarah" in entities
    
    def test_extract_dates(self, compressor):
        """Test extraction of dates in various formats."""
        messages = [
            HumanMessage(content="The meeting is on 12/25/2024 at 3:00 PM."),
            AIMessage(content="I'll schedule it for December 25, 2024.")
        ]
        
        entities = compressor._extract_entities(messages)
        
        # Should extract dates
        assert any("12/25/2024" in e or "2024" in e for e in entities)
        assert any("December" in e or "Dec" in e for e in entities)
    
    def test_extract_numbers_with_context(self, compressor):
        """Test extraction of numbers with context (currency, percentages)."""
        messages = [
            HumanMessage(content="The project costs $1,500 and has a 95% success rate."),
            AIMessage(content="We have 25 users signed up.")
        ]
        
        entities = compressor._extract_entities(messages)
        
        # Should extract numbers with context
        assert any("$1,500" in e or "$1" in e for e in entities)
        assert any("95%" in e for e in entities)
        assert any("25 users" in e or "25" in e for e in entities)
    
    def test_extract_acronyms(self, compressor):
        """Test extraction of acronyms."""
        messages = [
            HumanMessage(content="The API uses REST and JSON for data transfer."),
            AIMessage(content="We also support XML and CSV formats.")
        ]
        
        entities = compressor._extract_entities(messages)
        
        # Should extract acronyms
        assert "API" in entities
        assert "REST" in entities
        assert "JSON" in entities
        assert "XML" in entities
        assert "CSV" in entities
    
    def test_extract_quoted_text(self, compressor):
        """Test extraction of quoted text."""
        messages = [
            HumanMessage(content='The error message was "Connection timeout".'),
            AIMessage(content='Try using "retry logic" to handle it.')
        ]
        
        entities = compressor._extract_entities(messages)
        
        # Should extract quoted text
        assert "Connection timeout" in entities
        assert "retry logic" in entities
    
    def test_filter_common_words(self, compressor):
        """Test that common words are filtered out."""
        messages = [
            HumanMessage(content="The and for are but not you all can her was one our out day.")
        ]
        
        entities = compressor._extract_entities(messages)
        
        # Common words should be filtered
        assert "the" not in entities
        assert "and" not in entities
        assert "for" not in entities
        assert "are" not in entities


class TestRecentMessagePreservation:
    """Test recent message preservation."""
    
    @pytest.fixture
    def mock_llm(self):
        """Create a mock LLM."""
        llm = Mock(spec=ChatOpenAI)
        
        def mock_invoke(prompt):
            response = Mock()
            response.content = "Summary of conversation."
            return response
        
        llm.invoke = Mock(side_effect=mock_invoke)
        return llm
    
    def test_preserves_exact_number_of_recent_messages(self, mock_llm):
        """Test that exactly N recent messages are preserved."""
        compressor = IntelligentMemoryCompressor(llm=mock_llm)
        
        messages = [
            HumanMessage(content=f"Message {i}")
            for i in range(10)
        ]
        
        keep_recent = 3
        result = compressor.compress_history(messages, keep_recent=keep_recent)
        
        assert len(result.retained_messages) == keep_recent
    
    def test_preserves_most_recent_messages(self, mock_llm):
        """Test that the MOST recent messages are preserved."""
        compressor = IntelligentMemoryCompressor(llm=mock_llm)
        
        messages = [
            HumanMessage(content=f"Message {i}")
            for i in range(10)
        ]
        
        keep_recent = 3
        result = compressor.compress_history(messages, keep_recent=keep_recent)
        
        # Should preserve messages 7, 8, 9 (the last 3)
        assert result.retained_messages[0].content == "Message 7"
        assert result.retained_messages[1].content == "Message 8"
        assert result.retained_messages[2].content == "Message 9"
    
    def test_preserves_message_types(self, mock_llm):
        """Test that message types are preserved."""
        compressor = IntelligentMemoryCompressor(llm=mock_llm)
        
        messages = [
            HumanMessage(content="Human 1"),
            AIMessage(content="AI 1"),
            HumanMessage(content="Human 2"),
            AIMessage(content="AI 2"),
            HumanMessage(content="Human 3"),
            AIMessage(content="AI 3"),
        ]
        
        keep_recent = 2
        result = compressor.compress_history(messages, keep_recent=keep_recent)
        
        # Should preserve last 2 messages with correct types
        assert isinstance(result.retained_messages[0], HumanMessage)
        assert isinstance(result.retained_messages[1], AIMessage)


class TestCompressionTriggerThreshold:
    """Test compression trigger threshold."""
    
    @pytest.fixture
    def mock_llm(self):
        """Create a mock LLM."""
        llm = Mock(spec=ChatOpenAI)
        
        def mock_invoke(prompt):
            response = Mock()
            response.content = "Summary."
            return response
        
        llm.invoke = Mock(side_effect=mock_invoke)
        return llm
    
    def test_no_compression_for_short_history(self, mock_llm):
        """Test that short histories are not compressed."""
        compressor = IntelligentMemoryCompressor(llm=mock_llm)
        
        messages = [
            HumanMessage(content="Short message 1"),
            AIMessage(content="Short message 2"),
        ]
        
        keep_recent = 5  # More than message count
        result = compressor.compress_history(messages, keep_recent=keep_recent)
        
        # No compression should occur
        assert result.compression_ratio == 1.0
        assert result.summary == ""
        assert len(result.retained_messages) == len(messages)
    
    def test_compression_occurs_for_long_history(self, mock_llm):
        """Test that long histories are compressed."""
        compressor = IntelligentMemoryCompressor(llm=mock_llm)
        
        messages = [
            HumanMessage(content=f"Message {i} with some content")
            for i in range(20)
        ]
        
        keep_recent = 3
        result = compressor.compress_history(messages, keep_recent=keep_recent)
        
        # Compression should occur
        assert result.compression_ratio < 1.0
        assert len(result.summary) > 0
        assert len(result.retained_messages) == keep_recent
    
    def test_compression_reduces_token_count(self, mock_llm):
        """Test that compression actually reduces token count."""
        compressor = IntelligentMemoryCompressor(llm=mock_llm)
        
        messages = [
            HumanMessage(content=f"This is a longer message with more content {i}")
            for i in range(15)
        ]
        
        keep_recent = 3
        result = compressor.compress_history(messages, keep_recent=keep_recent)
        
        # Compressed token count should be less than original
        assert result.compressed_token_count < result.original_token_count
        assert result.original_token_count > 0
        assert result.compressed_token_count > 0


class TestTokenCounting:
    """Test token counting functionality."""
    
    @pytest.fixture
    def compressor(self):
        """Create a compressor with mock LLM."""
        mock_llm = Mock(spec=ChatOpenAI)
        return IntelligentMemoryCompressor(llm=mock_llm)
    
    def test_count_tokens_empty_string(self, compressor):
        """Test token counting for empty string."""
        count = compressor._count_tokens_tiktoken("")
        assert count == 0
    
    def test_count_tokens_simple_text(self, compressor):
        """Test token counting for simple text."""
        count = compressor._count_tokens_tiktoken("Hello world")
        assert count > 0
        assert count < 10  # Should be a small number
    
    def test_count_message_tokens(self, compressor):
        """Test counting tokens in messages."""
        messages = [
            HumanMessage(content="Hello"),
            AIMessage(content="Hi there"),
            HumanMessage(content="How are you?"),
        ]
        
        count = compressor._count_message_tokens(messages)
        assert count > 0
    
    def test_count_message_tokens_empty_list(self, compressor):
        """Test counting tokens in empty message list."""
        count = compressor._count_message_tokens([])
        assert count == 0


class TestSummaryGeneration:
    """Test summary generation."""
    
    @pytest.fixture
    def mock_llm(self):
        """Create a mock LLM that returns entity-rich summaries."""
        llm = Mock(spec=ChatOpenAI)
        
        def mock_invoke(prompt):
            # Extract entities from prompt
            if "entities:" in prompt.lower():
                lines = prompt.split('\n')
                for line in lines:
                    if 'entities:' in line.lower():
                        entities_part = line.split('entities:', 1)[1].strip()
                        if entities_part != "none identified":
                            entity_list = [e.strip() for e in entities_part.split(',')[:3]]
                            summary = f"Discussed: {', '.join(entity_list)}."
                        else:
                            summary = "Brief conversation."
                        break
                else:
                    summary = "Brief conversation."
            else:
                summary = "Brief conversation."
            
            response = Mock()
            response.content = summary
            return response
        
        llm.invoke = Mock(side_effect=mock_invoke)
        return llm
    
    def test_summary_includes_entities(self, mock_llm):
        """Test that summary includes extracted entities."""
        compressor = IntelligentMemoryCompressor(llm=mock_llm)
        
        messages = [
            HumanMessage(content="I met John in Paris yesterday."),
            AIMessage(content="That sounds great!"),
            HumanMessage(content="We discussed the API project."),
            AIMessage(content="Excellent progress."),
            HumanMessage(content="Recent message 1"),
            AIMessage(content="Recent message 2"),
        ]
        
        result = compressor.compress_history(messages, keep_recent=2)
        
        # Summary should include some entities
        assert len(result.summary) > 0
        # Check that at least one entity is mentioned
        assert any(entity in result.summary for entity in ["John", "Paris", "API"])
    
    def test_summary_not_empty_when_compressing(self, mock_llm):
        """Test that summary is not empty when compression occurs."""
        compressor = IntelligentMemoryCompressor(llm=mock_llm)
        
        messages = [
            HumanMessage(content=f"Message {i}")
            for i in range(10)
        ]
        
        result = compressor.compress_history(messages, keep_recent=3)
        
        # Summary should not be empty
        assert len(result.summary) > 0
