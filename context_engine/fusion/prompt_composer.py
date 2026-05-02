# context_engine/fusion/prompt_composer.py
"""
Prompt Composer — Layered Prompt Assembly from YAML Templates.

Reads prompt_templates.yaml once at init, resolves {variables} at runtime,
and returns a composed system prompt string.

Adding a new vertical overlay = adding a YAML block in prompt_templates.yaml.
Zero code changes required.

# Architecture (8 layers):
#   1. Identity       — who the AI is
#   2. Role & Persona — optional domain overlay
#   3. Domain Expertise — optional domain overlay
#   4. Business Context — user's business details
#   4.5. Knowledge Base — AI constraints from admin (templates, styles)
#   5. Behavioral Rules — citation, formatting, guardrails
#   6. Response Mode   — output format instructions
#   7. Tool Result Frame — how to interpret tool outputs (separate method)
"""

from pathlib import Path
from typing import Dict, Any, Optional

import yaml

from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("context-engine.prompt-composer")

_DEFAULT_YAML=Path(__file__).parent.parent / "config" / "prompt_templates.yaml"


class PromptComposer:
	"""
	Composes system prompts from layered YAML templates.

		Usage:
			composer = PromptComposer.from_yaml()          # loads default path
			prompt = composer.compose(domain="all")
			frame = composer.get_tool_result_frame()
	"""
	
	def __init__(self, templates: Dict[str, Any]) -> None:
		self._templates=templates
	
	# ── Factory ──────────────────────────────────────────────────
	
	@classmethod
	def from_yaml(cls, path: Optional[str] = None) -> "PromptComposer":
		"""Load templates from a YAML file."""
		yaml_path=Path(path) if path else _DEFAULT_YAML
		with open(yaml_path, "r", encoding="utf-8") as fh:
			data=yaml.safe_load(fh)
		logger.info("Prompt templates loaded", path=str(yaml_path), domains=list(data.get("domains", {}).keys()))
		return cls(data)
	
	# ── Public API ───────────────────────────────────────────────
	
	def compose(self, domain: str = "all", response_mode: str = "auto", business_description: str = "",
				kb_entries_block: str = "", ) -> str:
		"""
		Compose the full system prompt from layers 1-6.

			Args:
				domain: Optional overlay key (legal, ca, consulting, …)
				response_mode: Output format (auto, summary, tabular, …)
				business_description: Optional business description text
				kb_entries_block: Optional formatted text of KB entries

		Returns:
			Complete system prompt string ready for SystemMessage.
		"""
		domain_cfg=self._resolve_domain(domain)
		
		# Layer 1 — Identity
		identity=self._templates["identity"].format(domain_label=domain_cfg["label"],
													user_role=domain_cfg["user_role"], )
		
		# Layer 2 — Persona
		persona=domain_cfg["persona"]
		
		# Layer 3 — Domain Expertise
		expertise=domain_cfg["expertise"]
		
		# Layer 4 — Business Context
		biz_block=(f"Business description: {business_description}" if business_description else "")
		business_ctx=self._templates["business_context"].format(domain_label=domain_cfg["label"],
																business_description_block=biz_block, )
		
		# Layer 4.5 — Knowledge Base Context (Ambient Policies Only)
		kb_ctx=""
		if kb_entries_block:
			from context_engine.fusion.kb_resolution_mapper import build_ambient_prompt_block, \
				map_raw_kb_to_resolved_context
			from shared_layer.model.kb_contracts import ResolvedKBContext
			
			# Handle the typed ResolvedKBContext (primary path)
			if isinstance(kb_entries_block, ResolvedKBContext):
				ambient_text=build_ambient_prompt_block(kb_entries_block)
				if ambient_text and "knowledge_base_frame" in self._templates:
					kb_ctx=self._templates["knowledge_base_frame"].format(kb_entries_block=ambient_text, )
			# Handle raw list of dicts (backward compatibility)
			elif isinstance(kb_entries_block, list):
				resolved_kb=map_raw_kb_to_resolved_context(kb_entries_block)
				ambient_text=build_ambient_prompt_block(resolved_kb)
				if ambient_text and "knowledge_base_frame" in self._templates:
					kb_ctx=self._templates["knowledge_base_frame"].format(kb_entries_block=ambient_text, )
			# Handle raw string (legacy tests)
			elif isinstance(kb_entries_block, str) and "knowledge_base_frame" in self._templates:
				kb_ctx=self._templates["knowledge_base_frame"].format(kb_entries_block=kb_entries_block, )
		
		# Layer 5 — Behavioral Rules (all sub-keys)
		rules=self._templates["behavioral_rules"]
		citation=rules["citation"]
		formatting=rules["formatting"]
		guardrails=rules["guardrails"]
		
		# Layer 6 — Response Mode
		mode_key=(response_mode if response_mode in self._templates["response_modes"] else "auto")
		response_instruction=self._templates["response_modes"][mode_key]
		
		# Assemble
		sections=[identity, persona, expertise, business_ctx, kb_ctx, citation, formatting, guardrails,
				  f"RESPONSE MODE ({mode_key.upper()}):\n{response_instruction}", ]
		
		return "\n\n".join(s.strip() for s in sections if s and s.strip())
	
	def get_tool_result_frame(self) -> str:
		"""Layer 7 — text injected before tool result messages."""
		return (self._templates.get("tool_result_frame") or "").strip()
	
	# ── Internals ────────────────────────────────────────────────
	
	def _resolve_domain(self, domain: str) -> Dict[str, Any]:
		"""Resolve domain config, falling back to 'all'."""
		domains=self._templates.get("domains", {})
		cfg=domains.get(domain) or domains.get("all", {})
		# Ensure required keys exist
		cfg.setdefault("label", "Professional")
		cfg.setdefault("user_role", "professionals")
		cfg.setdefault("persona", "")
		cfg.setdefault("expertise", "")
		return cfg
