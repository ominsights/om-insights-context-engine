"""
PromptBuilder converts a list of context chunks into a structured prompt
to be sent to the LLM (e.g., Bedrock, OpenAI).
"""

from context_engine.models.mcp_context import MCPContext
from context_engine.models.session import Role


class PromptBuilder:
    """
    Builds the final optimized prompt for LLM using:
    - History from SessionMemoryStore
    - Contextual resources from ResourceLoader
    - AI summaries from BusinessSummaryStore
    """

    def __init__(self, max_history_turns: int = 5):
        self.max_history_turns = max_history_turns

    def build_prompt(self, context: MCPContext) -> str:
        prompt_sections = []

        # 1. Add Instruction Header
        prompt_sections.append(self._instruction())

        # 2. Add Resources
        if context.resources:
            prompt_sections.append("📘 Reference Materials:")
            for res in context.resources:
                prompt_sections.append(f"- {res.get('name')}: {res.get('content')}")

        # 3. Add Long-Term Memory (Summaries)
        if context.memory:
            prompt_sections.append("🧠 Business AI Summaries:")
            for key, val in context.memory.items():
                prompt_sections.append(f"- {key.replace('_', ' ').title()}: {val}")

        # 4. Add Chat History (Last N turns)
        if context.history:
            prompt_sections.append("🗣️ Conversation History:")
            recent_history = context.history[-self.max_history_turns:]
            for msg in recent_history:
                role = "User" if msg.role == Role.USER else "Assistant"
                prompt_sections.append(f"{role}: {msg.content}")

        # 5. Add Final User Question
        prompt_sections.append("🔍 Current User Query:")
        prompt_sections.append(context.request.query)

        return "\n\n".join(prompt_sections)

    def _instruction(self) -> str:
        return (
            "You are OmniInsights AI — an intelligent assistant helping SMBs with data-driven answers.\n"
            "Use the information provided below to respond accurately.\n"
            "Prefer factual and contextual answers over assumptions.\n"
            "If tools are required, invoke them precisely and avoid repetition.\n"
        )