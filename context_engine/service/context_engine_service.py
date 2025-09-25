# context_engine/service/context_engine_service.py

import logging
from typing import Dict
from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import HumanMessage

from context_engine.client.mcp.client import MCPClient
from context_engine.fusion.prompt_builder import PromptBuilder
from context_engine.memory.business_memory.business_memory_store import BusinessSummaryStore
from context_engine.memory.memory_coordinator import MemoryCoordinator
from context_engine.memory.session_memory.session_memory_store import SessionMemoryStore
from context_engine.models.mcp_context import MCPContext
from context_engine.models.request import Request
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

    def process_request(self, request: Request) -> Dict:
        logger.info("🧠 Starting OmniInsights Context Engine")
        # Memory (build + seed)
        memory_coordinator = MemoryCoordinator(self.session_memory_store, self.llm_model, max_token_limit=400)
        langchain_summary_memory, ctx = memory_coordinator.build(business_id=request.business_id, session_id=request.session_id)
        #We dont need ctx here since everything is already presetn in lc summary buffer
        # Context assembly (resources + prompt only)
        mcp_context = MCPContext(
            request=request,
            session_id=request.session_id,
            conversation_id=request.conversation_id,
            history=[m for m in langchain_summary_memory.chat_memory.messages if isinstance(m, HumanMessage)],  # memory supplies history downstream
            summary_memory=langchain_summary_memory.moving_summary_buffer
        )
        mcp_context.resources.extend(self.resource_loader.load_resources(request))

        # MCP tool stage (MCP-only)
        tool_stage = self.mcp_client.run_tools(mcp_context)

        messages = self.prompt_builder.synthesize(
            mcp_context,
            chat_history=langchain_summary_memory.chat_memory.messages,
            selection_message=tool_stage.selection_message,
            tool_result_messages=tool_stage.tool_result_messages,
            summary_memory=langchain_summary_memory.moving_summary_buffer
        )

        final_resp = self.llm_model.invoke(
            messages,
            config=getattr(mcp_context, "langchain_config", None),
        )
        text = getattr(final_resp, "content", str(final_resp))

        # Save memory (turn) + persist rolling summary
        memory_coordinator.after_turn(
            langchain_summary_memory,
            business_id=request.business_id,
            session_id=request.session_id,
            user_text=request.query,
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
            "debug_logs": tool_stage.debug_logs if request.debug else [],
        }