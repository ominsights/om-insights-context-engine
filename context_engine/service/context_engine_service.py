# context_engine/service/context_engine_service.py

import logging
from typing import Dict

from context_engine.client.mcp.client import MCPClient
from context_engine.fusion.prompt_builder import PromptBuilder
from context_engine.memory.business_memory.business_memory_store import BusinessSummaryStore
from context_engine.memory.session_memory.session_memory_store import SessionMemoryStore
from context_engine.models.mcp_context import MCPContext
from context_engine.models.mcp_request import MCPRequest
from context_engine.resources.resource_loader import ResourceLoader
from shared_layer.aws.adapters.bedrock_adapter import BedrockEmbeddingAdapter

from context_engine.memory.session_memory.langchain_session_memory import LCSessionMemory

logger = logging.getLogger(__name__)


class ContextEngineService:
    def __init__(
        self,
        mcp_client: MCPClient,
        bedrock_repository: BedrockEmbeddingAdapter,
        prompt_builder: PromptBuilder,
        agent_factory,  # kept for parity, unused here
        resource_loader: ResourceLoader,
        session_memory_store: SessionMemoryStore,
        summary_store: BusinessSummaryStore,
    ):
        self.mcp_client = mcp_client
        self.bedrock_repository = bedrock_repository
        self.prompt_builder = prompt_builder
        self.resource_loader = resource_loader
        self.session_memory_store = session_memory_store
        self.summary_store = summary_store

    def process_request(self, mcp_request: MCPRequest) -> Dict:
        logger.info("🧠 Starting OmniInsights Context Engine")

        # 0) Build LC memory for this session (backed by your store; TTL handled there)
        lc_memory = LCSessionMemory(
            store=self.session_memory_store,
            business_id=mcp_request.business_id,
            session_id=mcp_request.session_id,
            memory_key="chat_history",
            input_key="input",
            output_key="output",
            return_messages=True,
        )

        # 1) Context assembly (no chat history here)
        mcp_context = MCPContext(
            request=mcp_request,
            session_id=mcp_request.session_id,
            conversation_id=mcp_request.conversation_id,
            history=[],  # not used for prompting anymore
        )
        # stash memory if downstream wants it
        if not hasattr(mcp_context, "runtime"):
            mcp_context.runtime = {}
        mcp_context.runtime["lc_memory"] = lc_memory

        # 2) Resources + long-term summaries
        mcp_context.resources.extend(self.resource_loader.load_resources(mcp_request))

        summaries = self.summary_store.get_summaries(
            business_id=mcp_request.business_id,
            data_type=mcp_request.data_type.lower(),
        )
        if summaries:
            mcp_context.memory.update(summaries)

        # 3) Prompt (system/resources/summaries only)
        mcp_context.prompt = self.prompt_builder.build_prompt(mcp_context)

        # 4) Execute via MCP client (it will load + save LC memory around the LLM call)
        logger.info("🤖 Executing Agent via MCP Client")
        mcp_response = self.mcp_client.execute(mcp_context, memory=lc_memory)

        # 5) Capture structured response (no manual memory save needed)
        mcp_context.response = mcp_response.get("final_response")
        mcp_context.intent = mcp_response.get("intent")
        mcp_context.entities = mcp_response.get("entities")
        mcp_context.response_mode = mcp_response.get("response_mode")
        mcp_context.debug_logs.extend(mcp_response.get("debug_logs", []))

        # 6) Update long-term summaries if your logic requires it
        self.summary_store.update_summaries(mcp_context)

        logger.info("✅ Context Engine Completed Successfully")
        return {
            "response": mcp_context.response,
            "intent": mcp_context.intent,
            "entities": mcp_context.entities,
            "response_mode": mcp_context.response_mode,
            "debug_logs": mcp_context.debug_logs if mcp_request.debug else [],
        }


    #USe this for app level reset on ideal or logout or reset
    def reset_session(self, business_id: str, session_id: str) -> None:
        # Clears short-term memory (LCSessionMemory -> store.clear_context)
        LCSessionMemory(
            store=self.session_memory_store,
            business_id=business_id,
            session_id=session_id,
        ).clear()