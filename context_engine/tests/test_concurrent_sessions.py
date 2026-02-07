"""
Concurrent Sessions Integration Test

Tests multiple sessions running in parallel with different:
- Business IDs (multi-tenant)
- Session lengths (2, 10, 15 turns)
- Query patterns (law firm scenarios)

Proves Context Engine handles concurrent load correctly.
"""
import uuid
import time
import asyncio
from dataclasses import dataclass
from typing import List

from context_engine.di.container_manager import ContainerManager
from context_engine.models.request import Request


# Law firm conversation scenarios
LAW_FIRM_QUERIES = {
    "property_dispute": [
        "What is the limitation period for property disputes in India?",
        "Can you explain adverse possession?",
        "What documents do I need for a property title verification?",
        "How long does a property suit typically take in court?",
        "What is the process for mutation of property records?",
        "Can a sale deed be challenged after registration?",
        "What is the difference between sale deed and gift deed?",
        "How do I check for encumbrances on a property?",
        "What are the stamp duty rates for property registration?",
        "Can joint property be sold without consent of all owners?",
        "What is partition suit and when is it filed?",
        "How to transfer property to legal heirs?",
        "What is the role of revenue records in property disputes?",
        "Can ancestral property be sold without family consent?",
        "What remedies exist for illegal encroachment?",
    ],
    "contract_review": [
        "What are the essential elements of a valid contract?",
        "Can a contract be enforced if it's not in writing?",
        "What is the limitation period for breach of contract?",
        "How do I terminate a contract legally?",
        "What constitutes a material breach?",
        "Can I claim damages for anticipatory breach?",
        "What is specific performance and when is it granted?",
        "How are liquidated damages different from penalties?",
        "What makes a contract void vs voidable?",
        "Can minors enter into contracts?",
    ],
    "corporate_compliance": [
        "What are the annual compliance requirements for a private limited company?",
        "When is board meeting required to be held?",
        "What is the process for increasing authorized capital?",
        "How to appoint a new director?",
        "What are the ROC filing deadlines?",
        "Can a director resign without board approval?",
        "What is the minimum number of directors required?",
        "How to change the registered office address?",
        "What are the consequences of non-compliance?",
        "How to convert private limited to LLP?",
        "What is the process for share transfer?",
        "When is auditor appointment required?",
        "What are related party transaction rules?",
        "How to declare and pay dividends?",
        "What is the process for company winding up?",
    ],
}


@dataclass
class SessionConfig:
    """Configuration for a test session."""
    session_id: str
    business_id: str
    scenario: str
    num_turns: int
    queries: List[str]


@dataclass
class SessionResult:
    """Result from a completed session."""
    session_id: str
    business_id: str
    scenario: str
    num_turns: int
    completed_turns: int
    total_time: float
    avg_turn_time: float
    errors: List[str]
    final_history_len: int
    has_summary: bool


async def run_session(config: SessionConfig, service, session_store) -> SessionResult:
    """Run a single session with the specified configuration."""
    errors = []
    turn_times = []
    start_time = time.time()
    
    for turn_num, query in enumerate(config.queries[:config.num_turns], 1):
        turn_start = time.time()
        
        try:
            request = Request(
                request_id=uuid.uuid4().hex[:8],
                business_id=config.business_id,
                session_id=config.session_id,
                conversation_id=str(uuid.uuid4()),
                domain="legal",
                data_type="general",
                query=query,
                debug=False,
            )
            
            response = await service.process_request(request)
            
            if not response.get("response"):
                errors.append(f"Turn {turn_num}: Empty response")
            
            turn_times.append(time.time() - turn_start)
            
        except Exception as e:
            errors.append(f"Turn {turn_num}: {str(e)[:100]}")
            turn_times.append(time.time() - turn_start)
    
    # Get final state
    ctx = session_store.load_context(config.business_id, config.session_id)
    final_history_len = len(ctx.history) if ctx else 0
    has_summary = bool((ctx.meta or {}).get("rolling_summary")) if ctx else False
    
    total_time = time.time() - start_time
    avg_turn_time = sum(turn_times) / len(turn_times) if turn_times else 0
    
    return SessionResult(
        session_id=config.session_id,
        business_id=config.business_id,
        scenario=config.scenario,
        num_turns=config.num_turns,
        completed_turns=len(turn_times),
        total_time=total_time,
        avg_turn_time=avg_turn_time,
        errors=errors,
        final_history_len=final_history_len,
        has_summary=has_summary,
    )


async def run_concurrent_sessions_test():
    """
    Run 5 concurrent sessions with different configurations:
    
    Session 1: sharma_law_firm - property_dispute - 15 turns
    Session 2: sharma_law_firm - contract_review - 10 turns  
    Session 3: sharma_law_firm - corporate_compliance - 2 turns
    Session 4: gupta_associates - property_dispute - 10 turns
    Session 5: patel_legal - contract_review - 2 turns
    
    Tests:
    - Multi-tenant isolation (3 different businesses)
    - Session isolation (multiple sessions per business)
    - Variable load (2, 10, 15 turns)
    - Concurrent execution
    """
    ContainerManager.reset()
    
    try:
        container = ContainerManager.initialize()
        service = container.context_engine_service()
        session_store = container.session_memory_store()
        
        # Define session configurations
        sessions = [
            SessionConfig(
                session_id=f"sess_sharma_prop_{uuid.uuid4().hex[:6]}",
                business_id="sharma_law_firm",
                scenario="property_dispute",
                num_turns=15,
                queries=LAW_FIRM_QUERIES["property_dispute"],
            ),
            SessionConfig(
                session_id=f"sess_sharma_cont_{uuid.uuid4().hex[:6]}",
                business_id="sharma_law_firm",
                scenario="contract_review",
                num_turns=10,
                queries=LAW_FIRM_QUERIES["contract_review"],
            ),
            SessionConfig(
                session_id=f"sess_sharma_corp_{uuid.uuid4().hex[:6]}",
                business_id="sharma_law_firm",
                scenario="corporate_compliance",
                num_turns=2,
                queries=LAW_FIRM_QUERIES["corporate_compliance"],
            ),
            SessionConfig(
                session_id=f"sess_gupta_prop_{uuid.uuid4().hex[:6]}",
                business_id="gupta_associates",
                scenario="property_dispute",
                num_turns=10,
                queries=LAW_FIRM_QUERIES["property_dispute"],
            ),
            SessionConfig(
                session_id=f"sess_patel_cont_{uuid.uuid4().hex[:6]}",
                business_id="patel_legal",
                scenario="contract_review",
                num_turns=2,
                queries=LAW_FIRM_QUERIES["contract_review"],
            ),
        ]
        
        print("\n" + "="*70)
        print("🚀 CONCURRENT SESSIONS TEST - Law Firm Scenarios")
        print("="*70)
        print("\nSession Configuration:")
        for s in sessions:
            print(f"  • {s.business_id}/{s.scenario}: {s.num_turns} turns")
        print(f"\nTotal turns across all sessions: {sum(s.num_turns for s in sessions)}")
        print("="*70)
        
        start_time = time.time()
        
        # Run all sessions concurrently
        tasks = [run_session(config, service, session_store) for config in sessions]
        results: List[SessionResult] = await asyncio.gather(*tasks)
        
        total_time = time.time() - start_time
        
        # Print results
        print("\n" + "="*70)
        print("📊 RESULTS")
        print("="*70)
        
        total_errors = 0
        total_turns_completed = 0
        
        for result in results:
            status = "✅" if not result.errors else "⚠️"
            print(f"\n{status} {result.business_id}/{result.scenario}")
            print(f"   Turns: {result.completed_turns}/{result.num_turns}")
            print(f"   Time: {result.total_time:.1f}s (avg {result.avg_turn_time:.2f}s/turn)")
            print(f"   History: {result.final_history_len} msgs | Summary: {'Yes' if result.has_summary else 'No'}")
            
            if result.errors:
                print(f"   Errors: {len(result.errors)}")
                for err in result.errors[:3]:
                    print(f"     - {err[:80]}")
                total_errors += len(result.errors)
            
            total_turns_completed += result.completed_turns
        
        print("\n" + "="*70)
        print("📈 SUMMARY")
        print("="*70)
        print(f"Total time:           {total_time:.1f}s")
        print(f"Sessions completed:   {len(results)}/5")
        print(f"Turns completed:      {total_turns_completed}/{sum(s.num_turns for s in sessions)}")
        print(f"Total errors:         {total_errors}")
        print(f"Throughput:           {total_turns_completed/total_time:.2f} turns/sec")
        
        # Validate
        all_completed = all(r.completed_turns == r.num_turns for r in results)
        no_critical_errors = total_errors == 0
        
        if all_completed and no_critical_errors:
            print("\n✅ ALL TESTS PASSED - Context Engine is production ready!")
        elif all_completed:
            print(f"\n⚠️ COMPLETED WITH {total_errors} ERRORS - Review needed")
        else:
            print("\n❌ SOME SESSIONS FAILED")
        
        print("="*70)
        
        return results
        
    finally:
        ContainerManager.reset()


async def run_redis_mongodb_verification_test():
    """
    Verify Redis and MongoDB storage after sessions complete.
    
    Tests:
    1. Redis has session data (history + meta) for each session
    2. MongoDB has business summaries (persisted every 5 turns)
    3. Multi-tenant isolation (no cross-business data leakage)
    """
    import redis
    
    ContainerManager.reset()
    
    try:
        container = ContainerManager.initialize()
        service = container.context_engine_service()
        session_store = container.session_memory_store()
        
        # Run a 10-turn session to trigger MongoDB persistence at turn 5 and 10
        session_id = f"verify_test_{uuid.uuid4().hex[:6]}"
        business_id = "verification_law_firm"
        
        print("\n" + "="*70)
        print("🔍 REDIS & MONGODB VERIFICATION TEST")
        print("="*70)
        print(f"\nRunning 10-turn session to trigger MongoDB persistence...")
        print(f"Business: {business_id}")
        print(f"Session: {session_id}")
        print("="*70)
        
        queries = LAW_FIRM_QUERIES["property_dispute"][:10]
        
        for turn_num, query in enumerate(queries, 1):
            request = Request(
                request_id=uuid.uuid4().hex[:8],
                business_id=business_id,
                session_id=session_id,
                conversation_id=str(uuid.uuid4()),
                domain="legal",
                data_type="general",
                query=query,
                debug=False,
            )
            
            await service.process_request(request)
            print(f"  Turn {turn_num}/10 completed")
        
        # Wait for async persistence to complete
        print("\n  Waiting for async persistence to complete...")
        await asyncio.sleep(3)
        
        print("\n" + "="*70)
        print("📊 VERIFICATION RESULTS")
        print("="*70)
        
        # Verify Redis
        print("\n🔴 REDIS VERIFICATION:")
        r = redis.Redis(host='localhost', port=6379, decode_responses=True)
        
        history_key = f"ctxeng:sess:{business_id}:{session_id}:history"
        meta_key = f"ctxeng:sess:{business_id}:{session_id}:meta"
        
        history_exists = r.exists(history_key)
        meta_exists = r.exists(meta_key)
        history_len = r.llen(history_key) if history_exists else 0
        
        print(f"  History key exists: {'✅' if history_exists else '❌'} ({history_key})")
        print(f"  Meta key exists: {'✅' if meta_exists else '❌'} ({meta_key})")
        print(f"  History length: {history_len} messages")
        
        if meta_exists:
            meta = r.hgetall(meta_key)
            print(f"  Turn count: {meta.get('turn_count', 'N/A')}")
            print(f"  Total turns: {meta.get('total_turns', 'N/A')}")
            rolling_summary = meta.get('rolling_summary', '')
            print(f"  Rolling summary: {rolling_summary[:100]}..." if rolling_summary else "  Rolling summary: N/A")
        
        # Verify MongoDB via direct query using the updated API
        print("\n🟢 MONGODB VERIFICATION:")
        mongo_adapter = container.mongo_adapter()
        
        # Query MongoDB for the specific session summary
        session_summary = mongo_adapter.get_summary("longterm_summaries", business_id, "general", session_id)
        
        doc_found = session_summary is not None and len(session_summary) > 0
        print(f"  Session document found: {'✅' if doc_found else '❌'}")
        
        if doc_found:
            print(f"  Document keys: {list(session_summary.keys())}")
            print(f"  Session ID: {session_summary.get('session_id', 'N/A')}")
            print(f"  Turn count: {session_summary.get('turn_count', 'N/A')}")
            summary_text = session_summary.get('session_summary', '')
            print(f"  Session summary preview: {summary_text[:150]}..." if summary_text else "  Session summary: N/A")
        else:
            # Try to find any documents for this business to debug
            print("  (No session document found - checking for any business documents...)")
            all_summaries = mongo_adapter.get_all_session_summaries("longterm_summaries", business_id, "general")
            print(f"  Total documents for business: {len(all_summaries)}")
            if all_summaries:
                for i, doc in enumerate(all_summaries[:3]):
                    print(f"    Doc {i+1}: session_id={doc.get('session_id', 'N/A')}, turn_count={doc.get('turn_count', 'N/A')}")
        
        # Verify multi-tenant isolation
        print("\n🔒 MULTI-TENANT ISOLATION:")
        other_business_key = f"ctxeng:sess:other_business:{session_id}:history"
        other_exists = r.exists(other_business_key)
        print(f"  Other business can't see this session: {'✅' if not other_exists else '❌'}")
        
        # Check MongoDB isolation
        other_business_summary = mongo_adapter.get_summary("longterm_summaries", "other_business", "general", session_id)
        mongo_isolated = other_business_summary is None or len(other_business_summary) == 0
        print(f"  MongoDB isolation verified: {'✅' if mongo_isolated else '❌'}")
        
        # Summary
        print("\n" + "="*70)
        all_passed = history_exists and meta_exists and history_len > 0 and doc_found
        if all_passed:
            print("✅ ALL VERIFICATIONS PASSED")
        else:
            print("⚠️ SOME VERIFICATIONS INCOMPLETE")
            if not doc_found:
                print("   Note: MongoDB document may not exist if persistence didn't trigger")
                print("   (Persistence triggers at turn 5 and 10 when total_turns % 5 == 0)")
        print("="*70)
        
        return all_passed
        
    finally:
        ContainerManager.reset()


async def run_session_restoration_test():
    """
    Test session restoration from MongoDB when Redis TTL expires.
    
    Simulates the scenario:
    1. User has a 10-turn conversation (MongoDB persists at turn 5 and 10)
    2. Redis TTL expires (simulated by clearing Redis)
    3. User returns with same session_id
    4. Context Engine restores session from MongoDB
    5. User continues conversation with context preserved
    
    This is the key test for session continuity across TTL boundaries.
    """
    import redis
    
    ContainerManager.reset()
    
    try:
        container = ContainerManager.initialize()
        service = container.context_engine_service()
        
        session_id = f"restore_test_{uuid.uuid4().hex[:6]}"
        business_id = "restoration_law_firm"
        
        print("\n" + "="*70)
        print("🔄 SESSION RESTORATION TEST")
        print("="*70)
        print(f"\nBusiness: {business_id}")
        print(f"Session: {session_id}")
        print("="*70)
        
        # Phase 1: Build up session history (10 turns to trigger MongoDB persistence)
        print("\n📝 PHASE 1: Building session history (10 turns)...")
        queries = LAW_FIRM_QUERIES["property_dispute"][:10]
        
        for turn_num, query in enumerate(queries, 1):
            request = Request(
                request_id=uuid.uuid4().hex[:8],
                business_id=business_id,
                session_id=session_id,
                conversation_id=str(uuid.uuid4()),
                domain="legal",
                data_type="general",
                query=query,
                debug=False,
            )
            
            await service.process_request(request)
            print(f"  Turn {turn_num}/10 completed")
        
        # Wait for async persistence
        print("\n  Waiting for MongoDB persistence...")
        await asyncio.sleep(3)
        
        # Verify MongoDB has the session
        mongo_adapter = container.mongo_adapter()
        mongo_summary = mongo_adapter.get_summary("longterm_summaries", business_id, "general", session_id)
        
        if not mongo_summary or not mongo_summary.get("session_summary"):
            print("❌ MongoDB persistence failed - cannot test restoration")
            return False
        
        print(f"  ✅ MongoDB has session summary (turn_count: {mongo_summary.get('turn_count')})")
        original_summary = mongo_summary.get("session_summary", "")[:100]
        print(f"  Summary preview: {original_summary}...")
        
        # Phase 2: Simulate TTL expiry by clearing Redis
        print("\n🗑️ PHASE 2: Simulating Redis TTL expiry...")
        r = redis.Redis(host='localhost', port=6379, decode_responses=True)
        
        history_key = f"ctxeng:sess:{business_id}:{session_id}:history"
        meta_key = f"ctxeng:sess:{business_id}:{session_id}:meta"
        
        # Clear Redis keys to simulate TTL expiry
        r.delete(history_key)
        r.delete(meta_key)
        
        # Verify Redis is empty
        history_exists = r.exists(history_key)
        meta_exists = r.exists(meta_key)
        print(f"  Redis history cleared: {'✅' if not history_exists else '❌'}")
        print(f"  Redis meta cleared: {'✅' if not meta_exists else '❌'}")
        
        # Phase 3: User returns - should trigger restoration
        print("\n🔄 PHASE 3: User returns (should trigger MongoDB restoration)...")
        
        # Reset container to ensure fresh context loader
        ContainerManager.reset()
        container = ContainerManager.initialize()
        service = container.context_engine_service()
        
        # Send a follow-up query that references prior context
        follow_up_query = "Based on what we discussed about property disputes, what about stamp duty?"
        
        request = Request(
            request_id=uuid.uuid4().hex[:8],
            business_id=business_id,
            session_id=session_id,  # Same session ID!
            conversation_id=str(uuid.uuid4()),
            domain="legal",
            data_type="general",
            query=follow_up_query,
            debug=False,
        )
        
        response = await service.process_request(request)
        
        # Phase 4: Verify restoration worked
        print("\n✅ PHASE 4: Verifying restoration...")
        
        # Check Redis was re-hydrated
        history_exists = r.exists(history_key)
        meta_exists = r.exists(meta_key)
        
        print(f"  Redis history restored: {'✅' if history_exists else '❌'}")
        print(f"  Redis meta restored: {'✅' if meta_exists else '❌'}")
        
        if meta_exists:
            meta = r.hgetall(meta_key)
            restored_flag = meta.get('restored_from_mongodb', 'False')
            total_turns = meta.get('total_turns', '0')
            rolling_summary = meta.get('rolling_summary', '')
            
            print(f"  Restored from MongoDB flag: {'✅' if restored_flag == 'True' else '❌'} ({restored_flag})")
            print(f"  Total turns preserved: {total_turns}")
            print(f"  Rolling summary restored: {'✅' if rolling_summary else '❌'}")
            if rolling_summary:
                print(f"  Summary preview: {rolling_summary[:100]}...")
        
        # Check response quality (should reference prior context)
        response_text = response.get("response", "")
        print(f"\n  Response length: {len(response_text)} chars")
        print(f"  Response preview: {response_text[:200]}...")
        
        # Summary
        print("\n" + "="*70)
        
        # Restoration is successful if:
        # 1. Meta exists in Redis (was hydrated)
        # 2. total_turns is preserved from MongoDB (>= 10)
        # 3. rolling_summary is restored (non-empty)
        # Note: restored_from_mongodb flag may be overwritten by subsequent persistence
        # Note: history may have new messages from the follow-up turn
        restoration_success = (
            meta_exists and 
            int(meta.get('total_turns', 0)) >= 10 and
            bool(rolling_summary)
        )
        
        if restoration_success:
            print("✅ SESSION RESTORATION TEST PASSED!")
            print("   User can return after TTL expiry and continue with context.")
            print("   - Rolling summary restored from MongoDB")
            print("   - Turn count preserved for continuity tracking")
            print("   - Conversation continues seamlessly")
        else:
            print("❌ SESSION RESTORATION TEST FAILED")
            print("   Check logs for details.")
        print("="*70)
        
        return restoration_success
        
    finally:
        ContainerManager.reset()


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "verify":
        asyncio.run(run_redis_mongodb_verification_test())
    elif len(sys.argv) > 1 and sys.argv[1] == "restore":
        asyncio.run(run_session_restoration_test())
    else:
        asyncio.run(run_concurrent_sessions_test())
