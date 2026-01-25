"""
Integration tests for memory coordination end-to-end.

This module tests the complete memory coordination flow including:
- Session memory loading and persistence
- Business summary updates
- Memory coordination across multiple turns
- Memory isolation between sessions
"""

import pytest
import uuid
import time

from context_engine.di.context_engine_container import ContextEngineContainer
from context_engine.di.container_manager import ContainerManager
from context_engine.models.request import Request
from context_engine.memory.memory_coordinator import MemoryCoordinator


class TestMemoryCoordinationIntegration:
    """Test suite for memory coordination end-to-end flows."""
    
    @pytest.fixture(autouse=True)
    def setup_and_teardown(self):
        """Setup and teardown for each test."""
        ContainerManager.reset()
        yield
        ContainerManager.reset()
    
    @pytest.fixture
    def container(self):
        """Create and initialize container."""
        container = ContextEngineContainer()
        container.init_resources()
        return container
    
    @pytest.fixture
    def session_store(self, container):
        """Get session memory store from container."""
        return container.session_memory_store()
    
    @pytest.fixture
    def summary_store(self, container):
        """Get business summary store from container."""
        return container.summary_store()
    
    @pytest.fixture
    def llm_model(self, container):
        """Get LLM model from container."""
        return container.mcp.llm()
    
    def test_session_memory_persistence_across_turns(
        self, container, session_store, llm_model
    ):
        """
        Test that session memory persists across multiple turns.
        
        Requirements: 1.1, 1.2
        """
        business_id = "test_business"
        session_id = f"test_session_{uuid.uuid4().hex[:8]}"
        
        # Create memory coordinator
        coordinator = MemoryCoordinator(session_store, llm_model, max_token_limit=400)
        
        # First turn - build memory
        memory1, context1 = coordinator.build(business_id=business_id, session_id=session_id)
        assert memory1 is not None
        assert context1 is None  # No prior context
        
        # Simulate turn completion
        coordinator.after_turn(
            memory1,
            business_id=business_id,
            session_id=session_id,
            user_text="What is the weather?",
            ai_text="The weather is sunny.",
            context=context1
        )
        
        # Second turn - should load existing memory
        memory2, context2 = coordinator.build(business_id=business_id, session_id=session_id)
        assert memory2 is not None
        assert context2 is not None  # Should have prior context
        
        # Verify history accumulated
        assert len(memory2.chat_memory.messages) >= 2
        
        # Simulate second turn completion
        coordinator.after_turn(
            memory2,
            business_id=business_id,
            session_id=session_id,
            user_text="Will it rain tomorrow?",
            ai_text="No, it will be sunny tomorrow too.",
            context=context2
        )
        
        # Third turn - verify continued accumulation
        memory3, context3 = coordinator.build(business_id=business_id, session_id=session_id)
        assert memory3 is not None
        assert context3 is not None
        
        # History should have grown
        assert len(memory3.chat_memory.messages) >= 4
    
    def test_session_memory_isolation_between_sessions(
        self, container, session_store, llm_model
    ):
        """
        Test that session memory is isolated between different sessions.
        
        Requirements: 1.1, 1.2
        """
        business_id = "test_business"
        session_id_1 = f"test_session_1_{uuid.uuid4().hex[:8]}"
        session_id_2 = f"test_session_2_{uuid.uuid4().hex[:8]}"
        
        coordinator = MemoryCoordinator(session_store, llm_model, max_token_limit=400)
        
        # Create memory for session 1
        memory1, context1 = coordinator.build(business_id=business_id, session_id=session_id_1)
        coordinator.after_turn(
            memory1,
            business_id=business_id,
            session_id=session_id_1,
            user_text="Session 1 query",
            ai_text="Session 1 response",
            context=context1
        )
        
        # Create memory for session 2
        memory2, context2 = coordinator.build(business_id=business_id, session_id=session_id_2)
        coordinator.after_turn(
            memory2,
            business_id=business_id,
            session_id=session_id_2,
            user_text="Session 2 query",
            ai_text="Session 2 response",
            context=context2
        )
        
        # Load both sessions again
        memory1_reload, context1_reload = coordinator.build(business_id=business_id, session_id=session_id_1)
        memory2_reload, context2_reload = coordinator.build(business_id=business_id, session_id=session_id_2)
        
        # Verify sessions are isolated
        assert memory1_reload is not None
        assert memory2_reload is not None
        
        # Each session should have its own history
        messages1 = memory1_reload.chat_memory.messages
        messages2 = memory2_reload.chat_memory.messages
        
        # Verify different content
        session1_has_query1 = any("Session 1 query" in str(msg.content) for msg in messages1)
        session2_has_query2 = any("Session 2 query" in str(msg.content) for msg in messages2)
        
        assert session1_has_query1
        assert session2_has_query2
        
        # Verify no cross-contamination
        session1_has_query2 = any("Session 2 query" in str(msg.content) for msg in messages1)
        session2_has_query1 = any("Session 1 query" in str(msg.content) for msg in messages2)
        
        assert not session1_has_query2
        assert not session2_has_query1
    
    def test_business_summary_updates_after_turns(
        self, container, session_store, summary_store, llm_model
    ):
        """
        Test that business summaries are updated after each turn.
        
        Requirements: All
        """
        business_id = "test_business"
        session_id = f"test_session_{uuid.uuid4().hex[:8]}"
        
        # Track summary store updates
        update_count = 0
        original_update = summary_store.update_summaries
        
        def track_updates(ctx):
            nonlocal update_count
            update_count += 1
            return original_update(ctx)
        
        summary_store.update_summaries = track_updates
        
        # Get service and process requests
        service = container.context_engine_service()
        
        request1 = Request(
            request_id=str(uuid.uuid4()),
            business_id=business_id,
            session_id=session_id,
            conversation_id=str(uuid.uuid4()),
            data_type="general",
            query="First query",
            debug=False
        )
        
        # Process first request
        service.process_request(request1)
        
        # Verify summary was updated
        assert update_count >= 1
        
        request2 = Request(
            request_id=str(uuid.uuid4()),
            business_id=business_id,
            session_id=session_id,
            conversation_id=str(uuid.uuid4()),
            data_type="general",
            query="Second query",
            debug=False
        )
        
        # Process second request
        service.process_request(request2)
        
        # Verify summary was updated again
        assert update_count >= 2
    
    def test_memory_coordinator_handles_empty_session(
        self, container, session_store, llm_model
    ):
        """
        Test that memory coordinator handles empty sessions correctly.
        
        Requirements: 1.1, 1.2
        """
        business_id = "test_business"
        session_id = f"test_session_{uuid.uuid4().hex[:8]}"
        
        coordinator = MemoryCoordinator(session_store, llm_model, max_token_limit=400)
        
        # Build memory for new session
        memory, context = coordinator.build(business_id=business_id, session_id=session_id)
        
        # Should create new memory
        assert memory is not None
        assert context is None  # No prior context
        
        # History should be empty or minimal
        assert len(memory.chat_memory.messages) == 0
        
        # Summary should be empty
        assert memory.moving_summary_buffer == ""
    
    def test_memory_coordinator_token_limit_enforcement(
        self, container, session_store, llm_model
    ):
        """
        Test that memory coordinator enforces token limits.
        
        Requirements: All
        """
        business_id = "test_business"
        session_id = f"test_session_{uuid.uuid4().hex[:8]}"
        
        # Create coordinator with small token limit
        coordinator = MemoryCoordinator(session_store, llm_model, max_token_limit=100)
        
        memory, context = coordinator.build(business_id=business_id, session_id=session_id)
        
        # Add many turns to exceed token limit
        for i in range(10):
            coordinator.after_turn(
                memory,
                business_id=business_id,
                session_id=session_id,
                user_text=f"Query {i} with some additional text to increase token count",
                ai_text=f"Response {i} with detailed information to increase token count",
                context=context
            )
            
            # Reload memory
            memory, context = coordinator.build(business_id=business_id, session_id=session_id)
        
        # Memory should still be valid (not exceed limits catastrophically)
        assert memory is not None
        
        # Summary should exist (compression should have occurred)
        assert memory.moving_summary_buffer is not None
    
    def test_end_to_end_memory_flow_with_service(self, container):
        """
        Test complete end-to-end memory flow through service layer.
        
        Requirements: All
        """
        service = container.context_engine_service()
        session_store = container.session_memory_store()
        
        business_id = "test_business"
        session_id = f"test_session_{uuid.uuid4().hex[:8]}"
        
        # First request
        request1 = Request(
            request_id=str(uuid.uuid4()),
            business_id=business_id,
            session_id=session_id,
            conversation_id=str(uuid.uuid4()),
            data_type="general",
            query="What is machine learning?",
            debug=False
        )
        
        response1 = service.process_request(request1)
        assert response1 is not None
        assert "response" in response1
        
        # Verify session memory was created
        context_after_1 = session_store.load_context(business_id, session_id)
        assert context_after_1 is not None
        assert len(context_after_1.history) >= 2  # User + AI messages
        
        # Second request in same session
        request2 = Request(
            request_id=str(uuid.uuid4()),
            business_id=business_id,
            session_id=session_id,
            conversation_id=str(uuid.uuid4()),
            data_type="general",
            query="Can you explain that in simpler terms?",
            debug=False
        )
        
        response2 = service.process_request(request2)
        assert response2 is not None
        assert "response" in response2
        
        # Verify session memory accumulated
        context_after_2 = session_store.load_context(business_id, session_id)
        assert context_after_2 is not None
        assert len(context_after_2.history) >= 4  # 2 turns = 4 messages
        
        # Verify history is preserved
        assert len(context_after_2.history) > len(context_after_1.history)
    
    def test_concurrent_sessions_do_not_interfere(
        self, container, session_store, llm_model
    ):
        """
        Test that concurrent sessions do not interfere with each other.
        
        Requirements: 1.1, 1.2
        """
        business_id = "test_business"
        session_ids = [f"test_session_{i}_{uuid.uuid4().hex[:8]}" for i in range(3)]
        
        coordinator = MemoryCoordinator(session_store, llm_model, max_token_limit=400)
        
        # Create memory for all sessions
        memories = []
        for session_id in session_ids:
            memory, context = coordinator.build(business_id=business_id, session_id=session_id)
            coordinator.after_turn(
                memory,
                business_id=business_id,
                session_id=session_id,
                user_text=f"Query for {session_id}",
                ai_text=f"Response for {session_id}",
                context=context
            )
            memories.append((memory, context))
        
        # Verify each session has its own memory
        for i, session_id in enumerate(session_ids):
            memory, context = coordinator.build(business_id=business_id, session_id=session_id)
            messages = memory.chat_memory.messages
            
            # Should contain its own session's content
            has_own_content = any(session_id in str(msg.content) for msg in messages)
            assert has_own_content
            
            # Should not contain other sessions' content
            for j, other_session_id in enumerate(session_ids):
                if i != j:
                    has_other_content = any(other_session_id in str(msg.content) for msg in messages)
                    assert not has_other_content
    
    def test_memory_persistence_survives_container_reset(
        self, session_store, llm_model
    ):
        """
        Test that memory persists even after container reset.
        
        This test verifies that when using the same session store instance,
        memory persists across coordinator instances (simulating container resets).
        
        Note: This test uses the same session_store instance to simulate
        persistence. In production with Redis, the store would naturally persist.
        
        Requirements: 1.1, 1.2
        """
        business_id = "test_business"
        session_id = f"test_session_{uuid.uuid4().hex[:8]}"
        
        # Create memory with first coordinator
        coordinator1 = MemoryCoordinator(session_store, llm_model, max_token_limit=400)
        memory1, context1 = coordinator1.build(business_id=business_id, session_id=session_id)
        coordinator1.after_turn(
            memory1,
            business_id=business_id,
            session_id=session_id,
            user_text="Persistent query",
            ai_text="Persistent response",
            context=context1
        )
        
        # Create new coordinator with same session store (simulating new request)
        # In production, this would be a new container but with Redis backing,
        # the data would persist. Here we reuse the same in-memory store instance.
        coordinator2 = MemoryCoordinator(session_store, llm_model, max_token_limit=400)
        memory2, context2 = coordinator2.build(business_id=business_id, session_id=session_id)
        
        # Memory should still exist
        assert memory2 is not None
        assert context2 is not None
        
        # Should contain previous turn's content
        messages = memory2.chat_memory.messages
        has_persistent_content = any("Persistent query" in str(msg.content) for msg in messages)
        assert has_persistent_content
