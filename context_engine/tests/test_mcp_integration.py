import pytest

from context_engine.di.context_engine_container import ContextEngineContainer
from context_engine.models.mcp_request import MCPRequest
import uuid

@pytest.mark.integration
def test_context_engine_service_full_run():
    # Initialize DI container
    container = ContextEngineContainer()
    container.init_resources()
    container.wire(modules=["context_engine.tests.test_mcp_integration"])

    # Resolve service
    service = container.context_engine_service()

    # Build live test request
    request = MCPRequest(
        request_id=f"{uuid.uuid4().hex[:8]}",
        business_id="grand_venkatesa",
        session_id=f"test_sess_{uuid.uuid4().hex[:8]}",
        conversation_id=str(uuid.uuid4()),
        data_type="sales",
        query="What are all the awards Rajamouli earned , Tell me each year wise",
        debug=True
    )
    # request = MCPRequest(
    #     business_id="smb_001",
    #     session_id=f"test_sess_{uuid.uuid4().hex[:8]}",
    #     conversation_id=str(uuid.uuid4()),
    #     data_type="sales",
    #     query="Compare sales between March and February",
    #     debug=True
    # )

    # Run the service
    response = service.process_request(request)

    # Log the output
    print("🔁 FULL INTEGRATION TEST RESPONSE:")
    for key, value in response.items():
        print(f"{key}: {value}")

    # Validate minimal output
    assert response["response"] is not None
    assert isinstance(response["response"], str)
    assert response["response"] is not None
    assert isinstance(response["response"], str)

    intent = response.get("intent")
    if intent:
        assert "sales" in intent.lower() or "compare" in intent.lower()
    else:
        print("⚠️ Intent not extracted — skipping intent check")
