# Context Engine Runtime Architecture

Current-state map of the Context Engine runtime, verified against `context_engine/` and MCP Server code.
It shows route selection, recipe composition, universal steps, pre-LLM profiles, evidence planning, MCP execution, LLM usage, caches, DI wiring, and degradation paths.
Implemented names are used; planned-only ideas are intentionally omitted.

```mermaid
%%{init: {"flowchart": {"htmlLabels": true, "curve": "basis", "nodeSpacing": 35, "rankSpacing": 55}}}%%
flowchart TD
    Start["Request arrives at Context Engine"]:::det

    subgraph Legend["Legend"]
        LGDet["Green: deterministic or local control flow"]:::det
        LGLlm["Orange: LLM involved"]:::llm
        LGCache["Blue: cache read or write"]:::cache
        LGMcp["Purple: CE to MCP or MCP runtime"]:::mcp
        LGAsync["Gray: fire-and-forget async"]:::async
        LGFail["Red: failure, block, degrade, clarify"]:::fail
        LGDI["Violet: dependency injection wiring"]:::di
    end

    subgraph Entry["1. Entry and route selection"]
        Start --> QueryRoute["POST /v1/context-engine<br/>context_engine.api.routers.query"]:::det
        Start --> ExtractRoute["POST /v1/context-engine/extract<br/>context_engine.api.routers.structured_extraction"]:::det

        QueryRoute --> QueryHandler["process_conversational_query_request"]:::det
        QueryHandler --> CacheInterceptor["CacheInterceptor<br/>Layer 2 response cache selector"]:::cache

        CacheInterceptor -->|"Tier 1 exact hit"| ExactHit["Return cached InternalResponseBundle<br/>No recipe processor runs"]:::cache
        ExactHit --> ExactHooks["cache_hit_served hooks<br/>background eval or analytics"]:::async

        CacheInterceptor -->|"Tier 2 session semantic hit"| SemanticProcessor["RecipeRequestProcessor<br/>recipe=conversational_semantic_cache_continuation"]:::det
        CacheInterceptor -->|"miss, disabled, bypassed, or cache read failed"| QueryProcessor["RecipeRequestProcessor<br/>recipe=conversational_query"]:::det

        ExtractRoute --> ExtractBuilder["build_structured_extraction_request<br/>scope filters and allowed_tools"]:::det
        ExtractBuilder --> ExtractHandler["process_structured_extraction_request"]:::det
        ExtractHandler --> ExtractProcessor["RecipeRequestProcessor<br/>recipe=structured_extraction"]:::det

        CacheInterceptor -->|"cache read exception"| CacheFail["CACHE_BYPASSED warning<br/>continue to conversational_query"]:::fail
        CacheFail --> QueryProcessor
    end

    subgraph DI["2. DI container hierarchy"]
        CoreInfra["CoreInfraContainer<br/>config, runtime overrides, MongoDB, Redis, session stores,<br/>LLM roles: synthesis, fast, strong, refinement, summarization,<br/>telemetry"]:::di
        CEContainer["ContextEngineContainer<br/>feature composition root"]:::di
        CoreInfra --> CEContainer

        CacheContainer["CachingContainer<br/>response cache, tool cache, embeddings, similarity"]:::di
        MCPContainer["MCPServerAdapterContainer<br/>transport, discovery, selection, preparation,<br/>evidence planner, execution, recovery, postprocessors"]:::di
        ContextLoadContainer["ContextLoadingContainer<br/>session memory, Business Service KB, cross-session checkpoints"]:::di
        FusionContainer["FusionContainer<br/>context needs, active focus, plan refiner,<br/>MCP context assembler, prompt builder"]:::di
        ModelRoutingContainer["ModelRoutingContainer<br/>ModelSelector for request policy tier and timeout"]:::di
        AnswerQualityContainer["AnswerQualityContainer<br/>grounding guard and eval event writer"]:::di
        PostTurnContainer["PostTurnContainer<br/>persistence coordinator and summarization"]:::di
        CQContainer["ConversationalQueryContainer<br/>wires full query recipe, full pre-LLM profile, executors, processor"]:::di
        SCContainer["ConversationalSemanticCacheContinuationContainer<br/>wires semantic-cache continuation recipe and profile"]:::di
        SEContainer["StructuredExtractionContainer<br/>wires lean tool-only extraction recipe and profile"]:::di

        CEContainer --> CacheContainer
        CEContainer --> MCPContainer
        CEContainer --> ContextLoadContainer
        CEContainer --> FusionContainer
        CEContainer --> ModelRoutingContainer
        CEContainer --> AnswerQualityContainer
        CEContainer --> PostTurnContainer
        CEContainer --> CQContainer
        CEContainer --> SCContainer
        CEContainer --> SEContainer

        CQContainer --> QueryProcessor
        SCContainer --> SemanticProcessor
        SEContainer --> ExtractProcessor
    end

    subgraph Recipes["3. Named recipes and exact step composition"]
        QueryProcessor --> CQRecipe["ConversationalQueryRecipe<br/>name=conversational_query"]:::det
        CQRecipe --> CQPre["RunPreLLMProfileStep<br/>runner=conversational_query_pre_llm<br/>validates mcp_context, tool_result, langchain_memory, final_messages"]:::det
        CQPre --> CQLLM["LLMSynthesisStep"]:::llm
        CQLLM --> CQKB["KBRefinementStep<br/>conditional Pass 2"]:::llm
        CQKB --> CQGround["AnswerGroundingStep<br/>deterministic no-IO observation mode"]:::det
        CQGround --> CQPost["PostLLMStep<br/>schedule background persistence"]:::async
        CQPost --> CQPublic["PublicResponseStep<br/>build public response envelope"]:::det

        SemanticProcessor --> SCRecipe["ConversationalSemanticCacheContinuationRecipe<br/>name=conversational_semantic_cache_continuation"]:::det
        SCRecipe --> SCPre["RunPreLLMProfileStep<br/>runner=conversational_semantic_cache_pre_llm<br/>validates mcp_context and final_messages"]:::det
        SCPre --> SCLLM["LLMSynthesisStep"]:::llm
        SCLLM --> SCGround["AnswerGroundingStep"]:::det
        SCGround --> SCPost["PostLLMStep"]:::async
        SCPost --> SCPublic["PublicResponseStep"]:::det

        ExtractProcessor --> SERecipe["StructuredExtractionRecipe<br/>name=structured_extraction"]:::det
        SERecipe --> SEPre["RunPreLLMProfileStep<br/>runner=structured_extraction_pre_llm<br/>validates mcp_context and tool_result"]:::det
        SEPre --> SEResponse["StructuredResponseStep<br/>returns raw structured tool output"]:::det
    end

    subgraph Pool["4. Universal step pool in context_engine/pipeline/steps"]
        PoolRunPre["RunPreLLMProfileStep<br/>runs a named runner and enforces PreLLMProfileOutputContract"]:::det
        PoolLLM["LLMSynthesisStep<br/>invokes LLMExecutor"]:::llm
        PoolKB["KBRefinementStep<br/>conditional KB Pass 2"]:::llm
        PoolGround["AnswerGroundingStep<br/>grounding guard"]:::det
        PoolPost["PostLLMStep<br/>post-response dispatch"]:::async
        PoolPublic["PublicResponseStep<br/>public response bundle"]:::det
        PoolStructured["StructuredResponseStep<br/>structured extraction response<br/>StructuredToolResultExtractor helper"]:::det

        PoolNeeds["ContextNeedsStep<br/>deterministic context need detection"]:::det
        PoolSession["SessionMemoryLoadingStep<br/>current-session memory with fallback memory"]:::det
        PoolKBLoad["KnowledgeBaseLoadingStep<br/>Business Service KB load when selected or needed"]:::det
        PoolCross["CrossSessionLoadingStep<br/>checkpoint summaries when deterministic plan asks"]:::det
        PoolRefine["ContextPlanRefinementStep<br/>active focus plus optional fast LLM query refinement"]:::llm
        PoolMCPAsm["MCPContextAssemblyStep<br/>assemble MCPContext and policy"]:::det
        PoolTool["ToolExecutionStep<br/>delegates to MCPServerToolStageAdapter"]:::mcp
        PoolPrompt["PromptBuildStep<br/>compose final messages for Pass 1"]:::det
        PoolToolResult["ToolResultPreLLMResultStep<br/>finalize tool-only PreLLMResult"]:::det
        PoolSemantic["SemanticCacheContextStep<br/>build prompt-ready context from validated semantic-cache payload"]:::det

        PoolRunPre -.-> CQPre
        PoolRunPre -.-> SCPre
        PoolRunPre -.-> SEPre
        PoolLLM -.-> CQLLM
        PoolLLM -.-> SCLLM
        PoolKB -.-> CQKB
        PoolGround -.-> CQGround
        PoolGround -.-> SCGround
        PoolPost -.-> CQPost
        PoolPost -.-> SCPost
        PoolPublic -.-> CQPublic
        PoolPublic -.-> SCPublic
        PoolStructured -.-> SEResponse
    end

    subgraph PreLLM["5. Pre-LLM profile internals"]
        CQPre --> CQRunner["PipelineRunner<br/>conversational_query_pre_llm"]:::det
        CQRunner --> Needs1["ContextNeedsStep<br/>deterministic context plan seed"]:::det
        Needs1 --> ParallelLoad["ParallelStepGroup: context_loading<br/>asyncio.gather independent loaders"]:::det
        ParallelLoad --> SessionLoad["SessionMemoryLoadingStep<br/>Redis or store backed memory<br/>fallback memory on failure"]:::det
        ParallelLoad --> KBLoad["KnowledgeBaseLoadingStep<br/>loads BS KB only when selected or plan says candidate_kb_needed"]:::det
        ParallelLoad --> CrossLoad["CrossSessionLoadingStep<br/>loads other-session summaries only on explicit need"]:::det
        SessionLoad --> PlanRefine["ContextPlanRefinementStep<br/>active focus deterministic; optional fast LLM refinement"]:::llm
        KBLoad --> PlanRefine
        CrossLoad --> PlanRefine
        PlanRefine --> MCPAsm1["MCPContextAssemblyStep<br/>MCPContext, policy, response mode, strategy trace"]:::det
        MCPAsm1 --> ToolStep1["ToolExecutionStep<br/>MCP tool stage"]:::mcp
        ToolStep1 --> PromptBuild["PromptBuildStep<br/>system prefix, KB context, tools, history, user message"]:::det
        PromptBuild --> CQPreDone["PreLLMResult<br/>final_messages, mcp_context, langchain_memory"]:::det
        CQPreDone --> CQLLM

        SEPre --> SERunner["PipelineRunner<br/>structured_extraction_pre_llm"]:::det
        SERunner --> Needs2["ContextNeedsStep"]:::det
        Needs2 --> MCPAsm2["MCPContextAssemblyStep"]:::det
        MCPAsm2 --> ToolStep2["ToolExecutionStep"]:::mcp
        ToolStep2 --> ToolOnlyResult["ToolResultPreLLMResultStep<br/>no prompt build, no synthesis"]:::det
        ToolOnlyResult --> SEResponse

        SCPre --> SCRunner["PipelineRunner<br/>conversational_semantic_cache_pre_llm"]:::det
        SCRunner --> SemCtx["SemanticCacheContextStep<br/>validated session_cache_payload -> MCPContext and final_messages"]:::det
        SemCtx --> SCLLM

        PoolNeeds -.-> Needs1
        PoolNeeds -.-> Needs2
        PoolSession -.-> SessionLoad
        PoolKBLoad -.-> KBLoad
        PoolCross -.-> CrossLoad
        PoolRefine -.-> PlanRefine
        PoolMCPAsm -.-> MCPAsm1
        PoolMCPAsm -.-> MCPAsm2
        PoolTool -.-> ToolStep1
        PoolTool -.-> ToolStep2
        PoolPrompt -.-> PromptBuild
        PoolToolResult -.-> ToolOnlyResult
        PoolSemantic -.-> SemCtx
    end

    subgraph Adapter["6. ToolExecutionStep and CE-side MCP adapter"]
        ToolStep1 --> StageAdapter["MCPServerToolStageAdapter<br/>CE-facing tool stage"]:::mcp
        ToolStep2 --> StageAdapter

        StageAdapter --> Discovery["Discovery<br/>MCPToolLoader.load -> get_available_tools<br/>server filters by domain and tier<br/>bounded retry after stale transport"]:::mcp
        Discovery --> Selection["Selection<br/>generic help skip; conversational skip;<br/>active_tools deterministic; otherwise LLMToolSelector"]:::llm
        Selection --> Preparation["Preparation<br/>ids, arg hydration, dedupe, read-only collapse,<br/>deterministic safety net, policy cap, filter and scope injection, budget hints"]:::det
        Preparation --> EvidencePlan["Evidence planning<br/>ContractBoundEvidencePlanner"]:::llm
        EvidencePlan --> Execution["Execution<br/>ArtifactBoard phases or parallel ToolInvoker"]:::mcp
        Execution --> Recovery["Recovery<br/>only if all results empty and document-grounded<br/>original retrieval fallback plus optional fast LLM alternatives"]:::llm
        Recovery --> PostProcess["Postprocessing<br/>ToolResultProcessor and EnvelopeNormalizer"]:::det
        PostProcess --> ToolStageResult["ToolStageResult<br/>selection_message, tool_calls, tool_result_messages,<br/>tool metadata, execution_warnings"]:::det

        Selection -->|"LLM path"| ToolSelectorLLM["fast LLM bind_tools<br/>tool metadata is source of truth"]:::llm
        EvidencePlan --> RequiredSkeleton["Required evidence skeleton<br/>deterministic from requires/provides/input_contract"]:::det
        EvidencePlan --> OptionalPlanner["Optional evidence path<br/>fast LLM strict JSON then validation"]:::llm
        EvidencePlan --> EvidenceStatuses["EvidencePlan status<br/>planned, no_evidence_needed, scope_required,<br/>clarification_required, provider_unavailable,<br/>policy_blocked, planner_invalid"]:::det
        Recovery --> AltQueryLLM["fast LLM alternative query generation<br/>JSON array of 3 alternatives"]:::llm
    end

    subgraph Evidence["7. Evidence flow end to end"]
        ConsumerReq["Consumer tool selected<br/>requires evidence_chunks<br/>or accepts evidence_chunks optionally"]:::det
        RequiredSkeleton --> ConsumerReq
        OptionalPlanner --> ConsumerReq
        ConsumerReq --> ScopeCheck["Trusted scope check<br/>request.filters document_id, document_ids, project_id<br/>or concrete active_focus document id"]:::det
        ScopeCheck -->|"missing required scope"| ScopeRequired["scope_required<br/>provider is not guessed"]:::fail
        ScopeCheck -->|"optional no scope + explicit doc intent"| ClarifyNeeded["clarification_required<br/>ask for selected scope"]:::fail
        ScopeCheck -->|"optional no scope + no explicit doc intent"| NoEvidence["no_evidence_needed<br/>run tool without optional evidence"]:::det
        ScopeCheck -->|"scope present"| ProviderNode["Plan node<br/>provider=document_search<br/>source=uploaded_documents<br/>budget max_items, max_tokens, timeout_ms<br/>sufficiency min_items, requires_citations, on_insufficient"]:::det
        ProviderNode --> ApplyPlan["apply_evidence_plan<br/>insert provider before consumer,<br/>inject document/project scope and result budget"]:::det
        ApplyPlan --> ProviderCall["MCP execute document_search"]:::mcp
        ProviderCall --> SearchHandler["DocumentSearchHandler<br/>MongoDB document chunks<br/>overview, vector, text, lexical fallback"]:::mcp
        SearchHandler --> Chunks["evidence_chunks artifact<br/>results, citations, source refs"]:::det
        Chunks --> Sufficiency["ArtifactBoard sufficiency check<br/>item_count >= min_items"]:::det
        Sufficiency -->|"met"| InjectEvidence["Inject evidence_chunks into consumer target_arg<br/>add _artifact_context_meta"]:::det
        InjectEvidence --> ConsumerExec["MCP execute consumer tool with evidence"]:::mcp
        Sufficiency -->|"not met + on_insufficient=block"| EvidenceBlock["EVIDENCE_INSUFFICIENT<br/>consumer blocked"]:::fail
        Sufficiency -->|"not met + on_insufficient=degrade"| EvidenceDegrade["degrade<br/>consumer may run with insufficient or absent optional evidence"]:::fail
        Sufficiency -->|"not met + on_insufficient=clarify"| EvidenceClarify["clarify<br/>surface need for better scope or source"]:::fail
    end

    subgraph CEMCP["8. CE to MCP Server communication"]
        Discovery --> Transport["MultiServerTransport<br/>MCP Streamable HTTP /mcp"]:::mcp
        Execution --> ToolInvoker["ToolInvoker<br/>parallel per-tool execution, timeout isolation,<br/>Layer 1 tool cache around MCP calls"]:::cache
        ToolInvoker --> Transport

        Transport --> MCPGet["MCP meta-tool: get_available_tools<br/>returns tool definitions, schemas, contracts,<br/>provides/requires, input_contract, guidance"]:::mcp
        Transport --> MCPExecute["MCP meta-tool: execute_tool<br/>tool_name + arguments + domain + tier + business_id + trace"]:::mcp
    end

    subgraph MCPServer["9. MCP Server runtime after execute_tool"]
        MCPGet --> ToolGatewayDiscovery["tool_gateway.get_available_tools<br/>ToolCatalog.get_tools_for_business"]:::mcp
        ToolGatewayDiscovery --> ToolDefs["Tool definitions to CE<br/>selection_visibility, contract_role, side_effect,<br/>input_schema, output_schema, provides, requires, input_contract"]:::mcp
        ToolDefs --> Discovery

        MCPExecute --> Gateway["tool_gateway.execute_tool<br/>single access-control point"]:::mcp
        Gateway --> AccessCheck["Validate tool exists, enabled,<br/>tier allowed, vertical/domain allowed"]:::det
        AccessCheck -->|"denied"| AccessDenied["TOOL_NOT_FOUND, TOOL_DISABLED,<br/>UPGRADE_REQUIRED, DOMAIN_MISMATCH"]:::fail
        AccessCheck -->|"allowed"| ToolExecutor["ToolExecutor<br/>catalog lookup, idempotency guard,<br/>timeout runner, recorder"]:::mcp
        ToolExecutor --> ImplRouter["ToolImplementationRouter<br/>native, template, composite, external"]:::mcp

        ImplRouter --> TemplateExec["TemplateExecutor<br/>input resolution -> JSON schema validation -> prompt render -> LLM -> output validation"]:::llm
        TemplateExec --> ResolverRegistry1["InputResolverRegistry<br/>ordered resolvers before validation"]:::det
        ResolverRegistry1 --> AutoDoc["AutoDocumentResolver<br/>deterministic intent classification;<br/>semantic, text, regex document match;<br/>skips if evidence_chunks supplied"]:::det
        ResolverRegistry1 --> DocResolver["DocumentResolver<br/>document_id -> full document_text<br/>concatenates chunks up to cap"]:::det
        ResolverRegistry1 --> MultiDocResolver["MultiDocumentResolver<br/>document_ids -> document_texts"]:::det
        TemplateExec --> TemplateLLM["MCP template tool LLM<br/>tool-specific model, max_tokens, temperature"]:::llm

        ImplRouter --> NativeExec["NativeExecutor<br/>JSON schema validation -> handler registry -> shared resolvers -> Python handler"]:::mcp
        NativeExec --> NativeHandlers["NativeHandlerRegistry<br/>document_search and other native handlers"]:::mcp
        NativeHandlers --> SearchHandler

        ToolExecutor --> ExecLog["ToolExecutionRecorder<br/>execution log, completion logger, analytics update"]:::async
        TemplateLLM --> ExecResult["ExecutionResult<br/>success or typed error, latency_ms, tokens_used"]:::mcp
        NativeHandlers --> ExecResult
        AccessDenied --> ExecResult
        ExecResult --> MCPExecute
        MCPExecute --> ToolMessage["CE receives ToolMessage content<br/>success payload or error payload"]:::mcp
        ToolMessage --> ToolStageResult
    end

    subgraph PostLLM["10. Post-LLM flow"]
        CQLLM --> LLMExec["DefaultLLMExecutor<br/>ModelSelector chooses model role or tier, label, timeout<br/>raises LLMInvocationError on timeout or provider failure"]:::llm
        SCLLM --> LLMExec
        LLMExec --> Pass1["Pass 1 response text and token usage"]:::llm

        Pass1 --> KBDecision["KBRefinementStep.should_run<br/>KB templates/exemplars/checklists present,<br/>textual response, substantial output"]:::det
        KBDecision -->|"yes"| KBExec["DefaultKBRefinementExecutor<br/>Pass 2 refinement LLM with structured JSON,<br/>evidence reference, fact validation"]:::llm
        KBDecision -->|"no"| SkipKB["Skip KB refinement"]:::det
        KBExec -->|"accepted"| Refined["Refined answer"]:::llm
        KBExec -->|"parse, validation, timeout, error"| KBFailOpen["Return Pass 1 answer<br/>KB_REFINEMENT_* degraded warning"]:::fail
        SkipKB --> GroundInput["Answer text for grounding"]:::det
        Refined --> GroundInput
        KBFailOpen --> GroundInput

        GroundInput --> GroundExec["GroundingGuardExecutor<br/>derives grounding mode, extracts already available tool evidence,<br/>deterministic checks, writes observation fields"]:::det
        GroundExec --> PostDispatch["DefaultPostLLMExecutor<br/>schedules background post-turn work"]:::async
        PostDispatch --> Persistence["PersistenceCoordinator<br/>session memory write, rolling summary,<br/>MongoDB session checkpoint"]:::async
        Persistence --> SummaryLLM["summarization LLM<br/>compression, rollup, summary cap re-compression"]:::llm
        PostDispatch --> KBUsage["KB usage tracking to Business Service<br/>bounded, warning only"]:::async
        PostDispatch --> EvalHooks["PostTurnHookProtocol hooks<br/>eval events and analytics"]:::async
        PostDispatch --> PublicEnvelope["PublicResponseStep<br/>CEResponseData, tools_used, sources,<br/>context_strategy including recipe_name"]:::det
    end

    CQPublic --> PublicEnvelope
    SCPublic --> PublicEnvelope
    SEResponse --> ExtractEnvelope["Structured extraction response<br/>generic payload or structured failure object"]:::det

    subgraph LLMMap["11. All recipe-runtime LLM usage points and model roles"]
        FastRole["fast LLM role<br/>CoreInfraContainer.fast_llm"]:::llm
        SynthRole["synthesis LLM role<br/>CoreInfraContainer.llm plus ModelSelector"]:::llm
        StrongRole["strong LLM role<br/>available to ModelSelector for policy tiers"]:::llm
        RefinementRole["refinement LLM role<br/>CoreInfraContainer.refinement_llm"]:::llm
        SummaryRole["summarization LLM role<br/>CoreInfraContainer.summarization_llm"]:::llm
        MCPToolModel["MCP tool-specific model<br/>TemplateExecutor implementation.model"]:::llm

        FastRole --> PlanRefine
        FastRole --> ToolSelectorLLM
        FastRole --> OptionalPlanner
        FastRole --> AltQueryLLM
        SynthRole --> LLMExec
        StrongRole --> LLMExec
        RefinementRole --> KBExec
        SummaryRole --> SummaryLLM
        MCPToolModel --> TemplateLLM
    end

    subgraph CacheLayers["12. Caching layers and read/write locations"]
        L0["Layer 0 provider prefix cache<br/>automatic at LLM provider<br/>enabled by stable message ordering in prompt build"]:::cache
        L1["Layer 1 MCPToolCache<br/>inside ToolInvoker<br/>exact + semantic matching for tool results<br/>skipped when runtime artifacts are injected"]:::cache
        L2["Layer 2 response cache<br/>CacheInterceptor + TieredResponseCache<br/>Tier 1 exact, Tier 2 session semantic"]:::cache

        PromptBuild --> L0
        L0 --> LLMExec

        ToolInvoker -->|"read before execute_tool"| L1
        L1 -->|"hit"| ToolMessage
        ToolInvoker -->|"write successful non-artifact result"| L1

        CacheInterceptor -->|"read before recipe"| L2
        L2 -->|"exact hit"| ExactHit
        L2 -->|"semantic hit"| SemanticProcessor
        PublicEnvelope -->|"fire-and-forget write after cache miss"| L2Write["schedule_response_cache_write"]:::async
        L2Write --> L2
    end

    subgraph Failures["13. Failure and degradation paths"]
        FCache["Cache failure<br/>CACHE_BYPASSED warning, continue without cache"]:::fail
        FSession["Session memory load failure<br/>WARN_SESSION_MEMORY_DEGRADED, fallback memory"]:::fail
        FKB["KB load failure<br/>WARN_KB_LOAD_FAILED, continue without KB"]:::fail
        FCross["Cross-session load failure<br/>record load error, continue"]:::fail
        FRefine["Context plan refinement failure or low confidence<br/>keep deterministic plan"]:::fail
        FDiscovery["Tool discovery timeout or no tools<br/>empty ToolStageResult with warning"]:::fail
        FSelection["Tool selection timeout or error<br/>no tool calls plus warning"]:::fail
        FAdapter["MCP adapter unexpected exception<br/>empty ToolStageResult debug_logs"]:::fail
        FToolTimeout["ToolInvoker timeout<br/>ToolMessage: tool timed out"]:::fail
        FMCPTimeout["MCP ToolExecutionRunner timeout<br/>ExecutionResult status=TIMEOUT"]:::fail
        FLLM["Pass 1 LLM timeout or provider failure<br/>LLMInvocationError, request fails"]:::fail
        FEvidence["Evidence missing or insufficient<br/>scope_required, clarify, block, or degrade by on_insufficient"]:::fail
        FPost["PostLLM background failure<br/>logged and swallowed; user already has response"]:::fail

        CacheInterceptor -.-> FCache
        SessionLoad -.-> FSession
        KBLoad -.-> FKB
        CrossLoad -.-> FCross
        PlanRefine -.-> FRefine
        Discovery -.-> FDiscovery
        Selection -.-> FSelection
        StageAdapter -.-> FAdapter
        ToolInvoker -.-> FToolTimeout
        ToolExecutor -.-> FMCPTimeout
        LLMExec -.-> FLLM
        EvidencePlan -.-> FEvidence
        PostDispatch -.-> FPost
    end

    PublicEnvelope --> End["Response returned to caller"]:::det
    ExtractEnvelope --> End

    classDef det fill:#e8f5e9,stroke:#2e7d32,color:#0b3d16;
    classDef llm fill:#fff3e0,stroke:#ef6c00,color:#4a2600;
    classDef cache fill:#e3f2fd,stroke:#1565c0,color:#082b4c;
    classDef mcp fill:#ede7f6,stroke:#5e35b1,color:#1f0d3d;
    classDef async fill:#eeeeee,stroke:#616161,color:#212121;
    classDef fail fill:#ffebee,stroke:#c62828,color:#4a0000;
    classDef di fill:#f3e5f5,stroke:#8e24aa,color:#3d0f49;
```

Legend: green = deterministic, orange = LLM involved, blue = cache, purple = MCP boundary/runtime, gray = fire-and-forget async, red = failure/degradation, violet = DI wiring.
