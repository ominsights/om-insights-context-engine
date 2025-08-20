# context_engine/client/mcp/models.py
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

@dataclass
class ExecuteResult:
    final_response: str
    tool_calls: Optional[Any] = None
    debug_logs: Optional[List[str]] = None
    error: Optional[str] = None