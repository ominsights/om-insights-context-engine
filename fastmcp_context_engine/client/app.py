from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uuid
import logging

from fastmcp_context_engine.client.handler import process_request
from fastmcp_context_engine.models.mcp_request import MCPRequest
from fastmcp_context_engine.models.mcp_response import MCPResponse

logger = logging.getLogger(__name__)

app = FastAPI(
    title="OmInsights - MCP Client API",
    version="1.0.0",
)

# Optional CORS Setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_trace_id(request: Request, call_next):
    request.state.trace_id = str(uuid.uuid4())
    response = await call_next(request)
    response.headers["X-Trace-Id"] = request.state.trace_id
    return response


@app.post("/v1/context-engine", response_model=MCPResponse)
def context_engine_handler(
    mcp_request: MCPRequest,
    request: Request
):
    """
    API handler for OmInsights MCP Context Engine
    """

    try:
        logger.info(f"[{request.state.trace_id}] Incoming request received")

        response = process_request(mcp_request)

        return MCPResponse(success=True, data=response)

    except Exception as e:
        logger.error(f"[{request.state.trace_id}] Error: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal Server Error")


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/version")
def version():
    return {"service": "OmInsights MCP Client API", "version": "1.0.0"}