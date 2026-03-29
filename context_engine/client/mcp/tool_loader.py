# context_engine/client/mcp/tool_loader.py
"""
Tool Loader - Loads available tools from MCP server via the tool gateway.

Design:
- Calls get_available_tools to get filtered tool list based on business context
- Builds LangChain tool wrappers for LLM binding
- Tools are filtered server-side by domain and tier
"""

from typing import Any, Dict, List, Optional

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import create_model, Field

from context_engine.client.mcp.interfaces.interfaces import ToolLoader, MCPTransport
from context_engine.models.business_context import BusinessContext
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("tool-loader")


class MCPToolLoader(ToolLoader):
    """Loads tools from MCP server via get_available_tools gateway."""

    def __init__(self, transport: MCPTransport) -> None:
        self.transport = transport
        self._business_context: Optional[BusinessContext] = None

    def set_business_context(self, context: BusinessContext) -> None:
        """Set business context for tool filtering."""
        self._business_context = context

    async def load(self) -> List[BaseTool]:
        """Load available tools for the current business context."""
        tools: List[BaseTool] = []
        ctx = self._business_context or BusinessContext(business_id="anonymous")

        for server_name, session in self.transport.sessions.items():
            try:
                # Call get_available_tools to get filtered list
                result = await session.call_tool("get_available_tools", {"domain": ctx.domain, "tier": ctx.tier,
                                                                         "business_id": ctx.business_id})

                tool_data = self._extract_tool_data(result)
                tool_definitions = tool_data.get("tools", [])

                logger.info(f"Loaded {len(tool_definitions)} tools from {server_name}",
                            extra={"server": server_name, "domain": ctx.domain, "tier": ctx.tier,
                                   "business_id": ctx.business_id,
                                   "tool_names": [t.get("name") for t in tool_definitions]})

                # Build LangChain wrappers
                for tool_def in tool_definitions:
                    lc_tool = self._build_tool_wrapper(tool_def, session)
                    tools.append(lc_tool)

            except Exception as e:
                logger.error(f"Failed to load tools from {server_name}: {e}",
                             extra={"server": server_name, "error": str(e)})

        return tools

    def _extract_tool_data(self, result: Any) -> Dict[str, Any]:
        """Extract tool data from MCP response with robust error handling."""
        if isinstance(result, dict):
            return result

        if hasattr(result, "content"):
            content = result.content
            if isinstance(content, list) and content:
                first = content[0]
                if hasattr(first, "text"):
                    text = first.text
                    if not text or not text.strip():
                        logger.error("MCP response has empty text field",
                                     extra={"content_type": type(first).__name__,
                                            "content_attrs": dir(first)})
                        return {"tools": []}
                    try:
                        import json
                        return json.loads(text)
                    except json.JSONDecodeError as e:
                        logger.error(f"Failed to parse MCP response JSON: {e}",
                                     extra={"text_preview": text[:200], "error": str(e)})
                        return {"tools": []}
                # Some MCP responses may use different content structures
                logger.warning("MCP response content item has no 'text' attribute",
                               extra={"content_type": type(first).__name__})
            elif isinstance(content, list) and not content:
                logger.warning("MCP response has empty content list")
            return {"tools": []}

        logger.warning("Unexpected MCP response type",
                       extra={"type": type(result).__name__})
        return {"tools": []}

    def _compose_rich_description(self, tool_def: Dict[str, Any]) -> str:
        """
        Compose a rich tool description from all available guidance fields.
        
        The LLM tool selector sees this description when deciding which tools to call.
        Richer descriptions = better tool selection accuracy.
        """
        parts = [tool_def.get("description", "")]

        if tool_def.get("selection_hint"):
            parts.append(f"When to use: {tool_def['selection_hint']}")

        if tool_def.get("usage_examples"):
            examples = "; ".join(tool_def["usage_examples"][:4])
            parts.append(f"Example queries: {examples}")

        if tool_def.get("similar_tools_note"):
            parts.append(f"Note: {tool_def['similar_tools_note']}")

        return "\n".join(parts)

    def _build_tool_wrapper(self, tool_def: Dict[str, Any], session) -> BaseTool:
        """Build a LangChain tool that calls execute_tool gateway."""
        tool_name = tool_def["name"]
        description = self._compose_rich_description(tool_def)
        input_schema = tool_def.get("input_schema", {})

        args_model = self._build_args_model(tool_name, input_schema)
        ctx = self._business_context or BusinessContext(business_id="anonymous")

        async def execute_via_gateway(**kwargs) -> str:
            result = await session.call_tool("execute_tool",
                                             {"tool_name": tool_name, "arguments": kwargs, "domain": ctx.domain,
                                              "tier": ctx.tier, "business_id": ctx.business_id})
            return self._format_result(result)

        def execute_sync(**kwargs) -> str:
            import asyncio
            return asyncio.run(execute_via_gateway(**kwargs))

        return StructuredTool(name=tool_name, description=description, func=execute_sync, coroutine=execute_via_gateway,
                              args_schema=args_model)

    def _build_args_model(self, tool_name: str, input_schema: Dict[str, Any]):
        """Build Pydantic model from JSON schema.
        
        All fields are made optional at the LangChain level to allow
        MCP Server resolvers to inject missing values (e.g., auto_document_resolver
        injects document_id when not provided by the user). The MCP Server
        validates required fields AFTER resolvers run.
        """
        properties = input_schema.get("properties", {})

        fields = {}
        for field_name, field_info in properties.items():
            field_type = self._json_type_to_python(field_info.get("type", "string"))
            field_desc = field_info.get("description", "")
            default = field_info.get("default")
            fields[field_name] = (Optional[field_type], Field(default=default, description=field_desc))

        model_name = f"{tool_name.title().replace('_', '')}Args"
        return create_model(model_name, **fields)

    def _json_type_to_python(self, json_type: str) -> type:
        """Convert JSON Schema type to Python type."""
        type_map = {"string": str, "integer": int, "number": float, "boolean": bool, "array": list, "object": dict}
        return type_map.get(json_type, str)

    def _format_result(self, result: Any) -> str:
        """Format MCP result for LLM consumption."""
        import json

        if hasattr(result, "content"):
            content = result.content
            if isinstance(content, list) and content:
                first = content[0]
                if hasattr(first, "text"):
                    return first.text
            return str(content)

        if isinstance(result, dict):
            return json.dumps(result, indent=2)

        return str(result)
