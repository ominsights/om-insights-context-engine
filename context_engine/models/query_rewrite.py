# context_engine/models/query_rewrite.py
"""
Model for query rewrite results.

The rewritten query flows through the entire pipeline:
- Tool selection (better tool routing)
- Tool execution (better search results)
- Main LLM prompt (clearer understanding of user intent)
"""

from typing import List

from pydantic import BaseModel, Field


class RewrittenQuery(BaseModel):
	"""
	Result of query rewriting.

	When confidence is high, the rewritten query replaces the original
	throughout the pipeline. When low, the original passes through unchanged.
	"""
	original: str=Field(..., description="The user's original query")
	rewritten: str=Field(..., description="Context-expanded query")
	intent: str=Field(default="general",
		description="Detected intent: document_analysis, comparison, drafting, lookup, follow_up, general", )
	key_entities: List[str]=Field(default_factory=list,
		description="Key entities extracted: document names, party names, clause references, dates", )
	confidence: float=Field(default=1.0, ge=0.0, le=1.0,
		description="Confidence in the rewrite. Below threshold, original is used instead.", )
	was_rewritten: bool=Field(default=False,
		description="Whether the query was actually rewritten (False = passthrough)", )
	
	@property
	def effective_query(self) -> str:
		"""The query that should be used downstream."""
		return self.rewritten if self.was_rewritten else self.original