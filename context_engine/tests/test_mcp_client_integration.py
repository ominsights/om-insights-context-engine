import requests
import uuid
import json
import pytest

from context_engine.models.request import Request

# Hitting FastAPI Client Layer
BASE_URL = "http://localhost:8005/v1/context-engine"


def is_server_running():
    """Check if FastAPI server is running."""
    try:
        response = requests.get("http://localhost:8005/health", timeout=2)
        return response.status_code == 200
    except:
        return False


@pytest.mark.integration
@pytest.mark.skipif(not is_server_running(), reason="FastAPI server not running on port 8005")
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
    mcp_request = Request(
        request_id=str(uuid.uuid4()),
        business_id="skechers123",
        user_id="user123",
        session_id=str(uuid.uuid4()),
        conversation_id=str(uuid.uuid4()),
        query="I'm trying to build mcp server and client, check if the tools are called?",
        region="hyderabad",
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