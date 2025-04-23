from typing import Dict


import logging

from mcp.types import Role

from fastmcp_context_engine.client.mcp_client import MCPClient
from fastmcp_context_engine.fusion.prompt_builder import PromptBuilder
from fastmcp_context_engine.mcp_server.server_builder import MCPServerBuilder
from fastmcp_context_engine.memory.business_memory_store import BusinessSummaryStore
from fastmcp_context_engine.memory.session_memory_store import SessionMemoryStore
from fastmcp_context_engine.models.mcp_context import MCPContext, ChatMessage
from fastmcp_context_engine.models.mcp_request import MCPRequest
from fastmcp_context_engine.service.agents.planner_agent import PlannerAgent
from fastmcp_context_engine.service.retriever_factory import RetrieverFactory
from shared_layer.aws.adapters.bedrock_adapter import BedrockEmbeddingAdapter

logger = logging.getLogger(__name__)

class ContextEngineService:
    """
    OmInsights - FastMCP Context Engine Service Layer

    Core Responsibilities:
    - Context Initialization
    - Planning with PlannerAgent
    - Data Retrieval using RetrieverFactory
    - Memory Loading & Summaries Management
    - MCPServer Execution for Agentic Run
    - Response Generation & Persistence
    """

    def __init__(
        self,
        mcp_client: MCPClient,
        retriever_factory: RetrieverFactory,
        bedrock_repository: BedrockEmbeddingAdapter,
        planner_agent: PlannerAgent,
        prompt_builder: PromptBuilder,
        session_memory_store: SessionMemoryStore,
        summary_store: BusinessSummaryStore,
    ):
        self.mcp_client = mcp_client
        self.retriever_factory = retriever_factory
        self.bedrock_repository = bedrock_repository
        self.planner_agent = planner_agent
        self.prompt_builder = prompt_builder
        self.session_memory_store = session_memory_store
        self.summary_store = summary_store

    def process_request(self, mcp_request: MCPRequest) -> Dict:
        logger.info("Starting Context Engine Execution")

        # STEP 1: Load Existing Session Memory
        # existing_context = self.session_memory_store.load_context(
        #     business_id=mcp_request.business_id,
        #     session_id=mcp_request.session_id
        # )

        # STEP 2: Initialize MCPContext
        mcp_context = MCPContext(
            request=mcp_request,
            # history=existing_context.history if existing_context else [],
            session_id=mcp_request.session_id,
            conversation_id=mcp_request.conversation_id,
        )

        # STEP 3: Append User Message to History
        # mcp_context.history.append(ChatMessage(role=Role.USER, content=mcp_request.query))

        # STEP 4: Plan Detection using PlannerAgent
        logger.info("Running Planner Agent...")
        # plan = self.planner_agent.plan(mcp_context)
        #
        # mcp_context.intent = plan.intent
        # mcp_context.entities = plan.entities
        # mcp_context.active_tools = plan.tools
        #
        # logger.info(f"Plan identified: intent={plan.intent}, tools={plan.tools}, entities={plan.entities}")

        # STEP 5: Retrieve Data using Retrievers
        for tool_name in mcp_context.active_tools:
            retriever = self.retriever_factory.get_retriever(tool_name)
            chunks = retriever.retrieve(mcp_context)
            mcp_context.retrieved_chunks.extend(chunks)

        logger.info(f"Retrieved {len(mcp_context.retrieved_chunks)} chunks of data.")

        # STEP 6: Load Long-term AI Summaries from Summary Store
        ai_summaries = self.summary_store.get_summaries(
            business_id=mcp_request.business_id,
            data_type=mcp_request.data_type,
        )
        if ai_summaries:
            mcp_context.memory.update(ai_summaries)

        # STEP 7: Prepare clean MCPContext (Already done above)

        # STEP 8: Execute via MCP Client (HTTP call to MCP Server)
        logger.info("Executing MCP Request via MCP Client...")

        mcp_response = self.mcp_client.execute(mcp_context.dict())

        # STEP 9: Populate Context with MCP Response
        mcp_context.response = mcp_response.get("final_response")
        mcp_context.response_mode = mcp_response.get("response_mode")
        mcp_context.debug_logs.extend(mcp_response.get("debug_logs", []))

        # STEP 10: Append AI Response to History
        # mcp_context.history.append(ChatMessage(role=Role.USER, content=mcp_context.request.query))

        # STEP 11: Persist Updated Context (Short-term Memory)
        # self.session_memory_store.save_context(mcp_context)

        # STEP 12: Update Long-term Summaries (Optional)
        self.summary_store.update_summaries(mcp_context)

        logger.info("Context Engine Execution Completed Successfully")

        # STEP 13: Return API Response
        return {
            "response": mcp_context.response,
            "intent": mcp_context.intent,
            "entities": mcp_context.entities,
            "response_mode": mcp_context.response_mode,
            "debug_logs": mcp_context.debug_logs if mcp_request.debug else [],
        }