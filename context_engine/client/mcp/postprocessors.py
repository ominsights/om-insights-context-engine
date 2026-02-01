# context_engine/client/mcp/postprocessors.py
"""
Post-processors for tool result messages.

These processors run after tool execution to refine results before prompt building.
They handle different result types: raw search chunks, calculated results, structured data.
"""
import json
from typing import List, Dict, Any

from langchain_core.messages import BaseMessage

from context_engine.client.mcp.interfaces.interfaces import PostProcessor
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("postprocessor")


class ToolResultProcessor(PostProcessor):
    """
    Processes tool results based on their type.
    
    Handles different result formats:
    - Search results with raw_chunks: Filters by relevance score
    - Calculated results: Passes through unchanged
    - Structured data: Passes through unchanged
    
    This ensures we don't break results we don't understand while
    optimizing results we can improve.
    """

    def __init__(self, min_relevance_score: float = 80.0) -> None:
        self.min_relevance_score = min_relevance_score

    def process_tool_messages(self, messages: List[BaseMessage]) -> List[BaseMessage]:
        processed = []
        for message in messages:
            try:
                content = getattr(message, "content", "{}")
                payload = json.loads(content) if isinstance(content, str) else content
                
                if isinstance(payload, dict):
                    processed_payload = self._process_payload(payload)
                    message.content = json.dumps(processed_payload)
            except json.JSONDecodeError:
                # Not JSON - pass through as-is (might be plain text result)
                logger.debug("Tool result is not JSON, passing through")
            except Exception as e:
                logger.warning(f"Error processing tool result: {e}")
            
            processed.append(message)
        return processed

    def _process_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process payload based on its structure.
        
        Detection logic:
        - Has 'raw_chunks' with scores → search result, filter by score
        - Has calculated/structured data → pass through
        """
        # Search results with raw chunks - filter by relevance
        if "raw_chunks" in payload and isinstance(payload["raw_chunks"], list):
            return self._filter_search_results(payload)
        
        # Everything else passes through unchanged
        # This includes: calculated results, structured data, aggregations
        return payload

    def _filter_search_results(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Filter search results by relevance score.
        
        Removes low-relevance chunks while preserving other fields
        like calculations or metadata that may accompany the results.
        """
        raw_chunks = payload.get("raw_chunks", [])
        
        filtered_chunks = [
            chunk for chunk in raw_chunks
            if chunk.get("score", 0) >= self.min_relevance_score
        ]
        
        # Update raw_chunks
        payload["raw_chunks"] = filtered_chunks
        
        # Sync sources if present
        if "sources" in payload:
            payload["sources"] = payload["sources"][:len(filtered_chunks)]
        
        logger.debug(f"Filtered search results: {len(raw_chunks)} → {len(filtered_chunks)} chunks")
        
        return payload