# context_engine/fusion/__init__.py
"""
Fusion module - Context assembly and prompt building.

Combines retrieved data from various sources, removes duplicates,
constructs a coherent final prompt using weighted logic, and reranks chunks if needed.
"""

from context_engine.fusion.mcp_context_assembler import DefaultMCPContextAssembler
from context_engine.fusion.message_builder import DefaultMessageBuilder
from context_engine.fusion.prompt_builder import PromptBuilder
from context_engine.fusion.prompt_composer import PromptComposer
from context_engine.fusion.smart_context_manager import SmartContextManager
from context_engine.fusion.context_needs_detector import DeterministicContextNeedsDetector
from context_engine.fusion.context_plan_refiner import ContextPlanRefiner
from context_engine.fusion.active_focus_resolver import ActiveFocusResolver

__all__=["DefaultMCPContextAssembler", "DefaultMessageBuilder", "PromptBuilder", "PromptComposer",
		 "SmartContextManager", "DeterministicContextNeedsDetector", "ContextPlanRefiner",
		 "ActiveFocusResolver", ]
