import requests
import uuid
import json
import pytest

from fastmcp_context_engine.models.mcp_request import MCPRequest

# Hitting FastAPI Client Layer
BASE_URL = "http://localhost:8005/v1/context-engine"


@pytest.mark.integration
def test_service_layer_end_to_end():
    """
    Ultimate Integration Test:
    - Hits FastAPI Client :8005
    - Triggers Handler → ContextEngineService
    - Calls MCPClient.execute()
    - Hits MCPServer :8000 /mcp/execute
    - Returns Full Agentic Response
    """

    # Prepare your real MCPRequest
    mcp_request = MCPRequest(
        business_id="skechers123",
        user_id="user123",
        session_id=str(uuid.uuid4()),
        conversation_id=str(uuid.uuid4()),
        query="Why did my sales drop last month?",
        region="hyderabad",
        data_type="sales",
        metadata={"channel": "web", "source": "dashboard"},
        filters={"date_range": {"from": "2024-03-01", "to": "2024-03-31"}},
        preferences={"verbosity": "low"},
        response_mode="auto",
        debug=True,
    )

    # Hitting FastAPI Client Layer
    response = requests.post(
        BASE_URL,
        json=mcp_request.model_dump(),
        headers={"Content-Type": "application/json"},
        timeout=30,
    )

    assert response.status_code == 200, f"Unexpected Response: {response.text}"

    result = response.json()

    print("FINAL RESPONSE:")
    print(json.dumps(result, indent=2))

    assert result.get("success") is True
    assert "data" in result
    assert "response" in result["data"]