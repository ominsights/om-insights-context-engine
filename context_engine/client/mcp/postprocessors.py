# context_engine/client/mcp/postprocessors.py
import json
from typing import List
from langchain_core.messages import BaseMessage
from context_engine.client.mcp.interfaces.interfaces import PostProcessor

#TODO: Why is this name OSS right it can be anything for thta matter make sure we give right business names not the technical fucntionlaity wehre
# evre possible becasue thies eshould work for any vertical rigth so
class AOSSThresholdFilter(PostProcessor):
    def __init__(self, threshold: float = 80.0) -> None:
        self.threshold = threshold

    def process_tool_messages(self, messages: List[BaseMessage]) -> List[BaseMessage]:
        processed = []
        for m in messages:
            try:
                payload = json.loads(getattr(m, "content", "{}"))
                if isinstance(payload, dict) and "raw_chunks" in payload:
                    filtered = [c for c in payload["raw_chunks"] if c.get("score", 0) >= self.threshold]
                    payload["raw_chunks"] = filtered
                    if "sources" in payload:
                        payload["sources"] = payload["sources"][:len(filtered)]
                    m.content = json.dumps(payload)
            except Exception:
                pass
            processed.append(m)
        return processed