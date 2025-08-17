import logging
from typing import Dict, Optional

from context_engine.agents.agent_factory import AgentFactory
from context_engine.client.mcp_client import MCPClient
from context_engine.fusion.prompt_builder import PromptBuilder
from context_engine.memory.business_memory.business_memory_store import BusinessSummaryStore
from context_engine.memory.session_memory.session_memory_store import SessionMemoryStore
from context_engine.models.mcp_context import MCPContext
from context_engine.models.mcp_request import MCPRequest
from context_engine.models.session import SessionContext, ChatMessage, Role
from context_engine.resources.resource_loader import ResourceLoader
from shared_layer.aws.adapters.bedrock_adapter import BedrockEmbeddingAdapter
from shared_layer.logging.langfuse_logger import LangfuseLogger

logger = logging.getLogger(__name__)


class ContextEngineService:
    """
    OmniInsights - FastMCP Context Engine Service

    Responsibilities:
    - Load short-term session memory
    - Attach long-term AI summaries
    - Load contextual resources (e.g., glossary, constraints)
    - Dynamically generate optimized prompt
    - Orchestrate LLM agent via MCP Client
    - Persist memory (short-term + long-term)
    """

    def __init__(
            self,
            mcp_client: MCPClient,
            bedrock_repository: BedrockEmbeddingAdapter,
            prompt_builder: PromptBuilder,
            agent_factory: AgentFactory,
            resource_loader: ResourceLoader,
            session_memory_store: SessionMemoryStore,
            summary_store: BusinessSummaryStore,
    ):
        self.mcp_client = mcp_client
        self.bedrock_repository = bedrock_repository
        self.prompt_builder = prompt_builder
        self.agent_factory = agent_factory
        self.resource_loader = resource_loader
        self.session_memory_store = session_memory_store
        self.summary_store = summary_store

    def process_request(self, mcp_request: MCPRequest) -> Dict:
        logger.info("🧠 Starting OmniInsights Context Engine")
        # --- Langfuse Trace Start ---
        trace = LangfuseLogger.start_trace(
            name="context_engine_process",
            input_text=mcp_request.query,
            metadata={"business_id": mcp_request.business_id, "session_id": mcp_request.session_id}
        )
        try:
            # STEP 1: Load Short-Term Memory (session-level chat history)
            existing_context: Optional[SessionContext] = self.session_memory_store.load_context(
                business_id=mcp_request.business_id,
                session_id=mcp_request.session_id,
            )
            LangfuseLogger.log_step(trace, "load_session_memory", {}, str(bool(existing_context)))

            # STEP 2: Initialize Fresh MCPContext
            mcp_context = MCPContext(
                request=mcp_request,
                session_id=mcp_request.session_id,
                conversation_id=mcp_request.conversation_id,
                history=existing_context.history if existing_context else [],
            )

            # STEP 3: Dynamically attach contextual resources (domain rules, glossary, etc.)
            resources = self.resource_loader.load_resources(mcp_request)
            mcp_context.resources.extend(resources)
            LangfuseLogger.log_step(trace, "load_resources", {}, {"count": len(resources)})

            # STEP 4: Load Long-Term Memory (AI summaries by data_type)
            summaries = self.summary_store.get_summaries(
                business_id=mcp_request.business_id,
                data_type=mcp_request.data_type.lower(),
            )
            if summaries:
                mcp_context.memory.update(summaries)
            LangfuseLogger.log_step(trace, "load_summaries", {}, {"count": len(summaries or [])})

            # STEP 5: Build optimized prompt from context
            #TODO: Eliminate static steps above everytime a user query comes in, Only needed history upon conversations.
            prompt = self.prompt_builder.build_prompt(mcp_context)
            mcp_context.prompt = prompt
            LangfuseLogger.log_step(trace, "build_prompt", {}, prompt[:300])  # log truncated

            # STEP 6: Run Agent Execution via MCP Client (LangChain-based orchestrator)
            logger.info("🤖 Executing Agent via MCP Client")
            mcp_response = self.mcp_client.execute(mcp_context.dict(), trace)

            # STEP 7: Capture and persist LLM response
            mcp_context.response = mcp_response.get("final_response")
            mcp_context.intent = mcp_response.get("intent")
            mcp_context.entities = mcp_response.get("entities")
            mcp_context.response_mode = mcp_response.get("response_mode")
            mcp_context.debug_logs.extend(mcp_response.get("debug_logs", []))
            # Append current turn to history
            mcp_context.history.append(
                ChatMessage(role=Role.USER, content=mcp_context.request.query)
            )
            mcp_context.history.append(
                ChatMessage(role=Role.ASSISTANT, content=mcp_context.response)
            )
            # STEP 8: Save Short-Term Memory
            self.session_memory_store.save_context(
                SessionContext(
                    business_id=mcp_context.request.business_id,
                    session_id=mcp_context.session_id,
                    history=mcp_context.history
                )
            )

            # STEP 9: Update Long-Term AI Summary Store
            self.summary_store.update_summaries(mcp_context)

            logger.info("✅ Context Engine Completed Successfully")

            # STEP 10: Return Structured Response
            response_payload =  {
                "response": mcp_context.response,
                "intent": mcp_context.intent,
                "entities": mcp_context.entities,
                "response_mode": mcp_context.response_mode,
                "debug_logs": mcp_context.debug_logs if mcp_request.debug else [],
            }

            # --- End Trace ---
            LangfuseLogger.end_trace(trace, mcp_context.response, metadata={"status": "success"})
            return response_payload
        except Exception as e:
            LangfuseLogger.log_error(trace, e, step_name="process_request")
            LangfuseLogger.end_trace(trace, "Error", metadata={"status": "failed"})
        raise