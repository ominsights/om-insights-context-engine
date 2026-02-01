"""
End-to-End Integration Test for Context Engine

Real production-like test - no mocking, actual services.
Tests the full 3-phase flow (PRE-LLM, LLM, POST-LLM) over 20 turns.
"""
import uuid
import time
import asyncio

from context_engine.di.container_manager import ContainerManager
from context_engine.models.request import Request


# Restaurant assistant conversation - realistic multi-turn scenario
CONVERSATION_TURNS = [
    "What's on your menu today?",
    "Do you have any vegetarian options?",
    "What's the most popular dish?",
    "How spicy is the chicken biryani?",
    "Can I get it mild?",
    "What drinks do you recommend with biryani?",
    "Do you have mango lassi?",
    "What's the price for chicken biryani and mango lassi?",
    "How long will the order take?",
    "Can I add a dessert?",
    "What desserts do you have?",
    "Is the gulab jamun fresh?",
    "I'll take 2 gulab jamuns",
    "What's my total now?",
    "Do you deliver to downtown?",
    "What's the delivery fee?",
    "Can I pay with card?",
    "Do you have any ongoing offers?",
    "Apply the 10% discount please",
    "Confirm my final order",
]


async def run_20_turn_test():
    """
    Real end-to-end test - 20 turns, no mocking.
    """
    ContainerManager.reset()
    
    try:
        container = ContainerManager.initialize()
        
        service = container.context_engine_service()
        session_store = container.session_memory_store()
        
        session_id = f"test_{uuid.uuid4().hex[:8]}"
        business_id = "drunken_monkey"
        
        print("\n" + "="*70)
        print("🚀 20-Turn End-to-End Integration Test (Real Services)")
        print("="*70)
        
        turn_times = []
        start_time = time.time()
        
        for turn_num, query in enumerate(CONVERSATION_TURNS, 1):
            turn_start = time.time()
            
            request = Request(
                request_id=uuid.uuid4().hex[:8],
                business_id=business_id,
                session_id=session_id,
                conversation_id=str(uuid.uuid4()),
                data_type="general",
                query=query,
                debug=False,
            )
            
            response = await service.process_request(request)
            
            turn_time = time.time() - turn_start
            turn_times.append(turn_time)
            
            # Get current state
            ctx = session_store.load_context(business_id, session_id)
            meta = ctx.meta or {} if ctx else {}
            history_len = len(ctx.history) if ctx else 0
            turn_count = meta.get("turn_count", 0)
            rolling_summary = meta.get("rolling_summary", "")
            
            response_text = response.get("response", "")[:120]
            
            print(f"\n[Turn {turn_num:02d}] ({turn_time:.1f}s) | History: {history_len} | TC: {turn_count}")
            print(f"  Q: {query}")
            print(f"  A: {response_text}...")
            
            if rolling_summary and turn_num % 5 == 0:
                print(f"  📝 Summary: {rolling_summary[:100]}...")
            
            # Brief pause between turns
            if turn_num < len(CONVERSATION_TURNS):
                await asyncio.sleep(0.3)
        
        total_time = time.time() - start_time
        
        # Final state
        final_ctx = session_store.load_context(business_id, session_id)
        final_meta = final_ctx.meta or {} if final_ctx else {}
        
        print("\n" + "="*70)
        print("📊 RESULTS")
        print("="*70)
        print(f"Total time:        {total_time:.1f}s")
        print(f"Avg per turn:      {sum(turn_times)/len(turn_times):.2f}s")
        print(f"Fastest turn:      {min(turn_times):.2f}s")
        print(f"Slowest turn:      {max(turn_times):.2f}s")
        print(f"Final history:     {len(final_ctx.history) if final_ctx else 0} messages")
        print(f"Final turn count:  {final_meta.get('turn_count', 0)}")
        print(f"Rolling summary:   {final_meta.get('rolling_summary', 'N/A')[:200]}...")
        print("="*70)
        
        # Validate - turn_count resets after compression, so we just verify we completed all turns
        # and history is bounded (compression working). Max should be around 40-50 based on config.
        assert len(final_ctx.history) <= 50, f"History should be bounded, got {len(final_ctx.history)}"
        assert final_meta.get("rolling_summary"), "Should have a rolling summary after 20 turns"
        print("\n✅ TEST PASSED")
        
    finally:
        ContainerManager.reset()


if __name__ == "__main__":
    asyncio.run(run_20_turn_test())
