from typing import List, Dict, Any

from shared_layer.logging import StructuredLogger
from shared_layer.model.kb_contracts import (ResolvedKBContext, KBArtifactShape, KBAppliedTrace)

logger=StructuredLogger.get_logger("context-engine.kb-mapper")


def map_raw_kb_to_resolved_context(raw_entries: List[Dict[str, Any]]) -> ResolvedKBContext:
	"""
	Transforms the raw dictionaries returned by Business Service into
	the strongly-typed ResolvedKBContext runtime contract.
	"""
	resolved=ResolvedKBContext()
	
	for entry in raw_entries:
		try:
			shape=KBArtifactShape(entry.get("entry_type", "policy"))
		except ValueError:
			# Fallback for old data or mismatched taxonomy
			shape=KBArtifactShape.POLICY
		
		trace=KBAppliedTrace(entry_id=entry.get("entry_id", "unknown"), title=entry.get("title", ""), shape=shape,
							 scope_matched=entry.get("scope", "unknown"), priority=entry.get("priority", 50),
							 ambient=entry.get("auto_apply", False))
		resolved.trace.append(trace)
		resolved.total_token_cost+=entry.get("token_count", 0)
		
		# Route entry to the appropriate bucket
		if shape==KBArtifactShape.POLICY:
			resolved.policies.append(entry)
		elif shape==KBArtifactShape.STYLE_GUIDE:
			resolved.style_guides.append(entry)
		elif shape==KBArtifactShape.TERMINOLOGY:
			resolved.terminologies.append(entry)
		elif shape==KBArtifactShape.TEMPLATE_SCHEMA:
			resolved.templates.append(entry)
		elif shape==KBArtifactShape.CHECKLIST:
			resolved.checklists.append(entry)
		elif shape==KBArtifactShape.EXEMPLAR:
			resolved.exemplars.append(entry)
		elif shape==KBArtifactShape.BOILERPLATE:
			resolved.templates.append(entry)  # Boilerplate goes with templates
		else:
			resolved.policies.append(entry)
	
	logger.debug(f"Mapped {len(raw_entries)} KB entries into ResolvedKBContext")
	return resolved


def build_ambient_prompt_block(resolved: ResolvedKBContext) -> str:
	"""
	Renders ALL user-selected KB entries into a text block for System Prompt injection.
	
	In V1, users explicitly choose which KB entries to apply per query.
	Every selected entry should be injected regardless of type — the user
	made a deliberate choice to include it.
	"""
	blocks=[]
	
	if resolved.policies:
		blocks.append("## Policies & Instructions")
		for p in resolved.policies:
			blocks.append(f"[{p.get('title')}]\n{p.get('content', '')}")
	
	if resolved.style_guides:
		blocks.append("## Tone & Style Requirements")
		for sr in resolved.style_guides:
			blocks.append(f"[{sr.get('title')}]\n{sr.get('content', '')}")
	
	if resolved.terminologies:
		blocks.append("## Glossary & Terminology")
		for t in resolved.terminologies:
			blocks.append(f"[{t.get('title')}]\n{t.get('content', '')}")
	
	if resolved.templates:
		blocks.append("## Templates & Formats (FOLLOW THIS STRUCTURE)")
		for t in resolved.templates:
			blocks.append(f"[{t.get('title')}]\n{t.get('content', '')}")
	
	if resolved.checklists:
		blocks.append("## Checklists & Criteria")
		for c in resolved.checklists:
			blocks.append(f"[{c.get('title')}]\n{c.get('content', '')}")
	
	if resolved.exemplars:
		blocks.append("## Reference Examples (MATCH THIS QUALITY)")
		for e in resolved.exemplars:
			blocks.append(f"[{e.get('title')}]\n{e.get('content', '')}")
	
	return "\n\n".join(blocks)