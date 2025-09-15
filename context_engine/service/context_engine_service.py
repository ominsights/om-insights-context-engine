# context_engine/service/context_engine_service.py

import logging
from typing import Dict
from langchain_core.language_models import BaseLanguageModel
from context_engine.client.mcp.client import MCPClient
from context_engine.fusion.prompt_builder import PromptBuilder
from context_engine.memory.business_memory.business_memory_store import BusinessSummaryStore
from context_engine.memory.memory_coordinator import MemoryCoordinator
from context_engine.memory.session_memory.session_memory_store import SessionMemoryStore
from context_engine.models.mcp_context import MCPContext
from context_engine.models.mcp_request import MCPRequest
from context_engine.resources.resource_loader import ResourceLoader
from shared_layer.aws.adapters.bedrock_adapter import BedrockEmbeddingAdapter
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
        llm_model: BaseLanguageModel,
    ):
        self.mcp_client = mcp_client
        self.bedrock_repository = bedrock_repository
        self.prompt_builder = prompt_builder
        self.resource_loader = resource_loader
        self.session_memory_store = session_memory_store
        self.summary_store = summary_store
        self.llm_model = llm_model

    def process_request(self, mcp_request: MCPRequest) -> Dict:
        logger.info("🧠 Starting OmniInsights Context Engine")
        # Memory (build + seed)
        mem = MemoryCoordinator(self.session_memory_store, self.llm_model, max_token_limit=1600)
        summary_memory, ctx = mem.build(business_id=mcp_request.business_id, session_id=mcp_request.session_id)

        # Context assembly (resources + prompt only)
        mcp_context = MCPContext(
            request=mcp_request,
            session_id=mcp_request.session_id,
            conversation_id=mcp_request.conversation_id,
            history=[],  # memory supplies history downstream
        )
        mcp_context.resources.extend(self.resource_loader.load_resources(mcp_request))

        # MCP tool stage (MCP-only)
        tool_stage = self.mcp_client.run_tools(mcp_context)

        chat_history = mem.history(summary_memory)
        messages = self.prompt_builder.synthesize(
            mcp_context,
            chat_history=chat_history,
            selection_message=tool_stage.selection_message,
            tool_result_messages=tool_stage.tool_result_messages,
        )

        final_resp = self.llm_model.invoke(
            messages,
            config=getattr(mcp_context, "langchain_config", None),
        )
        text = getattr(final_resp, "content", str(final_resp))

        # Save memory (turn) + persist rolling summary
        mem.after_turn(
            summary_memory,
            business_id=mcp_request.business_id,
            session_id=mcp_request.session_id,
            user_text=mcp_request.query,
            ai_text=text,
            ctx=ctx,
        )

        # Long-term summaries
        mcp_context.response = text
        self.summary_store.update_summaries(mcp_context)

        logger.info("✅ Context Engine Completed Successfully")
        return {
            "response": text,
            "response_mode": getattr(mcp_context, "response_mode", None),
            "debug_logs": tool_stage.debug_logs if mcp_request.debug else [],
        }