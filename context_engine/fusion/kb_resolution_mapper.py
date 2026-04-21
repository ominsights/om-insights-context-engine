from typing import List, Dict, Any, Optional

from shared_layer.logging import StructuredLogger
from shared_layer.model.kb_contracts import (ResolvedKBContext, KBArtifactShape, KBAppliedTrace)

logger=StructuredLogger.get_logger("context-engine.kb-mapper")


def _parse_artifact_shape(entry: Dict[str, Any]) -> Optional[KBArtifactShape]:
	raw_shape=entry.get("entry_type")
	try:
		return KBArtifactShape(raw_shape)
	except (TypeError, ValueError):
		logger.warning("Skipping KB entry with unknown entry_type",
					   extra={"entry_id": entry.get("entry_id", "unknown"),
							  "title": entry.get("title", ""),
							  "entry_type": raw_shape})
		return None


def map_raw_kb_to_resolved_context(raw_entries: List[Dict[str, Any]]) -> ResolvedKBContext:
	"""
	Transforms the raw dictionaries returned by Business Service into
	the strongly-typed ResolvedKBContext runtime contract.
	"""
	resolved=ResolvedKBContext()
	
	for entry in raw_entries:
		shape=_parse_artifact_shape(entry)
		if shape is None:
			continue
		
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
			logger.warning("Skipping KB entry with unsupported artifact shape",
						   extra={"entry_id": entry.get("entry_id", "unknown"), "shape": shape.value})
			continue

		trace=KBAppliedTrace(entry_id=entry.get("entry_id", "unknown"), title=entry.get("title", ""), shape=shape,
							 scope_matched=entry.get("scope", "unknown"), priority=entry.get("priority", 50),
							 ambient=entry.get("auto_apply", False))
		resolved.trace.append(trace)
		resolved.total_token_cost+=entry.get("token_count", 0)
	
	logger.debug(f"Mapped {len(raw_entries)} KB entries into ResolvedKBContext")
	return resolved


def build_ambient_prompt_block(resolved: ResolvedKBContext) -> str:
	"""
	Renders resolved KB entries into a text block for System Prompt injection.
	
	Only ambient KB shapes are rendered here. Templates, checklists,
	exemplars, and boilerplate are selective artifacts for Pass 2 refinement.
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
	
	return "\n\n".join(blocks)
