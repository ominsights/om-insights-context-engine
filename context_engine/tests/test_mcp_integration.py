import uuid
import pytest
import time

from context_engine.di.context_engine_container import ContextEngineContainer
from context_engine.models.request import Request


@pytest.mark.integration
@pytest.mark.asyncio
async def test_context_engine_service_full_run_persists_memory(monkeypatch):
    container = ContextEngineContainer()
    try:
        container.init_resources()
        container.wire(modules=["context_engine.tests.test_mcp_integration"])

        service = container.context_engine_service()
        session_store = container.session_memory_store()
        summary_store = container.summary_store()

        # Spy on long-term summary updates (don't change behavior)
        calls = {"update_summaries": 0}
        orig_update = summary_store.update_summaries

        def _spy_update_summaries(ctx):
            calls["update_summaries"] += 1
            return orig_update(ctx)

        monkeypatch.setattr(summary_store, "update_summaries", _spy_update_summaries)

        start_time = time.time()
        session_id = f"test_sess_{uuid.uuid4().hex[:8]}"

        request1 = Request(
            request_id=uuid.uuid4().hex[:8],
            business_id="grand_venkatesa",
            session_id=session_id,
            conversation_id=str(uuid.uuid4()),
            data_type="general",
            query="What are all the awards Rajamouli earned? Tell me year-wise.",
            debug=True,
        )

        request2 = Request(
            request_id=uuid.uuid4().hex[:8],
            business_id="grand_venkatesa",
            session_id=session_id,
            conversation_id=str(uuid.uuid4()),
            data_type="general",
            query="In short, explain how Rajamouli performed from 2020 to 2024.",
            debug=True,
        )

        # ---------- Turn 1 ----------
        resp1 = await service.process_request(request1)

        assert isinstance(resp1, dict)
        assert resp1.get("response"), "First response should not be empty"

        ctx_after_1 = session_store.load_context("grand_venkatesa", session_id)
        assert ctx_after_1 is not None, "Session context should be created after first turn"
        assert len(ctx_after_1.history) >= 2, "History should include user + assistant messages"

        rs1 = (ctx_after_1.meta or {}).get("rolling_summary", "")
        assert isinstance(rs1, str), "rolling_summary should be a string after first turn"

        # ---------- Turn 2 ----------
        resp2 = await service.process_request(request2)

        assert isinstance(resp2, dict)
        assert resp2.get("response"), "Second response should not be empty"

        ctx_after_2 = session_store.load_context("grand_venkatesa", session_id)
        assert ctx_after_2 is not None
        assert len(ctx_after_2.history) >= 4, "History should accumulate across turns in same session"

        rs2 = (ctx_after_2.meta or {}).get("rolling_summary", "")
        assert isinstance(rs2, str), "rolling_summary should be a string after second turn"

        assert calls["update_summaries"] >= 2, "update_summaries should be called per turn"

        print("🔁 Integration responses:")
        print("Turn 1:", resp1.get("response", "")[:300])
        print("Turn 2:", resp2.get("response", "")[:300])
        print("rolling_summary (after turn 2):", rs2[:300])

        duration = time.time() - start_time
        print(f"\nTotal time for 2 requests end-to-end: {duration:.2f} seconds")

    finally:
        try:
            store = container.session_memory_store()
            if hasattr(store, "stop_gc"):
                store.stop_gc()
        finally:
            container.shutdown_resources()