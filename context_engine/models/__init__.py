# Models Module
#
# The Models module contains shared data models that define the structure and format of requests, context, responses, and tool input/output within the application.
#
# Key Components:
#   • mcp_context.py: Defines the evolving context object, incorporating memory and ensuring contextual consistency.
#   • request.py: Represents the structure of API requests, ensuring proper formatting and validation.
#   • mcp_response.py: Defines the final output structure, including the answer, debug information, and updated context.
#   • tool_schema.py: Provides the schema for tool input and output, ensuring consistency and adherence to expected formats.
#
# Future Enhancements:
#   • Tool Call Logs: Implement logging for tool calls to enhance traceability and provide insights into tool usage and performance.
#   • Session Scoring Model: Develop a session scoring model with metrics like quality_score and relevance_score to evaluate interaction effectiveness.
#
# The Models module ensures consistency and standardization across different components of the system, facilitating seamless communication and data exchange.


# Business Context
from context_engine.models.business_context import BusinessContext
# Cache Models
from context_engine.models.cache_models import (ToolCacheEntry, CompressedHistory, OptimizedContext, )
# Context Loading Models
from context_engine.models.context_loading import ParallelLoadResult
from context_engine.models.context_needs import ContextNeeds
from context_engine.models.context_strategy import (ContextPlan, ContextPlanRefinement, ContextStrategyActual,
												   ContextStrategyTrace)
from context_engine.models.grounding import (EvalEvent, GroundingAction, GroundingEvaluationInput,
											 GroundingEvidenceSnapshot, GroundingGuardResult, GroundingMode)
# Phase Results
from context_engine.models.phase_results import PreLLMResult, LLMResult

__all__=["ToolCacheEntry", "CompressedHistory", "OptimizedContext", "ParallelLoadResult", "ContextNeeds",
		 "ContextPlan", "ContextStrategyActual", "ContextStrategyTrace", "BusinessContext",
		 "ContextPlanRefinement", "GroundingMode", "GroundingAction", "GroundingGuardResult",
		 "GroundingEvidenceSnapshot", "GroundingEvaluationInput", "EvalEvent",
		 # Phase results
		 "PreLLMResult", "LLMResult", ]
