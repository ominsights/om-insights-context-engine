# context_engine/service/context_engine_service.py

import logging
from typing import Dict

from langchain.memory import ConversationSummaryBufferMemory
from langchain_core.language_models import BaseLanguageModel

from context_engine.client.mcp.client import MCPClient
from context_engine.fusion.prompt_builder import PromptBuilder
from context_engine.memory.business_memory.business_memory_store import BusinessSummaryStore
from context_engine.memory.langchain_history_adapter import LCMessageHistoryAdapter
from context_engine.memory.session_memory.session_memory_store import SessionMemoryStore
from context_engine.models.mcp_context import MCPContext
from context_engine.models.mcp_request import MCPRequest
from context_engine.models.session import SessionContext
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
        # --- NEW: load prior context to seed summary -------------------------
        ctx = self.session_memory_store.load_context(
            mcp_request.business_id, mcp_request.session_id
        )
        prior_summary = (ctx.meta or {}).get("rolling_summary", "") if ctx and ctx.meta else ""

        # 0) Build LangChain memory (history adapter + rolling summary)
        history_adapter = LCMessageHistoryAdapter(
            store=self.session_memory_store,
            business_id=mcp_request.business_id,
            session_id=mcp_request.session_id,
        )
        summary_memory = ConversationSummaryBufferMemory(
            llm=self.llm_model,
            chat_memory=history_adapter,
            return_messages=True,
            max_token_limit=1600,  # tune as needed
            initial_summary=prior_summary,
        )

        # 1) Context assembly (no manual history here)
        mcp_context = MCPContext(
            request=mcp_request,
            session_id=mcp_request.session_id,
            conversation_id=mcp_request.conversation_id,
            history=[],  # kept empty; memory handles history+summary
        )

        # 2) Resources + long-term summaries
        mcp_context.resources.extend(self.resource_loader.load_resources(mcp_request))

        # 3) Prompt from system/resources only (memory will be appended downstream)
        mcp_context.prompt = self.prompt_builder.build_prompt(mcp_context)

        # 4) Execute via MCP client with LangChain memory
        logger.info("🤖 Executing Agent via MCP Client")
        mcp_response = self.mcp_client.execute(mcp_context, memory=summary_memory)

        # 5) Capture structured response
        mcp_context.response = mcp_response.get("final_response")

        # --- NEW: persist updated rolling summary ----------------------------
        updated_summary = getattr(summary_memory, "moving_summary_buffer", None) or \
                          getattr(summary_memory, "buffer", None)
        if updated_summary:
            if ctx is None:  # create context shell if none existed
                ctx = SessionContext(
                    business_id=mcp_request.business_id,
                    session_id=mcp_request.session_id,
                    history=[],
                    meta={}
                )
            ctx.meta = dict(ctx.meta or {})
            ctx.meta["rolling_summary"] = updated_summary
            self.session_memory_store.save_context(ctx)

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