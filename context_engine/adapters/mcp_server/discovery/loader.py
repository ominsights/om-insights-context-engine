# context_engine/adapters/mcp_server/tool_loader.py
"""
Tool Loader - Loads available tools from MCP server via the tool gateway.

Design:
- Calls get_available_tools to get filtered tool list based on business context
- Builds LangChain tool wrappers for LLM binding
- Tools are filtered server-side by domain and tier
"""

import asyncio
import copy
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import anyio
import httpx
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import create_model, Field

from context_engine.adapters.mcp_server.protocols import ToolLoader, MCPTransport
from context_engine.adapters.mcp_server.models import BusinessContext
from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("tool-loader")


class MCPToolLoader(ToolLoader):
	"""Loads tools from MCP server via get_available_tools gateway."""

	def __init__(self, transport: MCPTransport, *, discovery_cache_ttl_seconds: float = 300.0,
				 discovery_cache_max_entries: int = 256) -> None:
		self.transport=transport
		self._cache_ttl_seconds=max(0.0, float(discovery_cache_ttl_seconds or 0.0))
		self._cache_max_entries=max(0, int(discovery_cache_max_entries or 0))
		self._definition_cache: OrderedDict[Tuple[str, str, str, str], tuple[float, List[Dict[str, Any]]]]=OrderedDict()
		self._cache_lock=asyncio.Lock()

	async def load(self, context: BusinessContext, *, use_cache: bool = True) -> List[BaseTool]:
		"""Load available tools for the current request's immutable business context."""
		tools: List[BaseTool]=[]
		ctx=context

		for server_name, session in list(self.transport.sessions.items()):
			try:
				tool_definitions=await self._load_tool_definitions(server_name, session, ctx, use_cache=use_cache)

				logger.info(f"Loaded {len(tool_definitions)} tools from {server_name}",
							extra={"server": server_name, "domain": ctx.domain, "tier": ctx.tier,
								   "business_id": ctx.business_id,
								   "tool_names": [t.get("name") for t in tool_definitions]})

				# Build LangChain wrappers
				for tool_def in tool_definitions:
					lc_tool=self._build_tool_wrapper(tool_def, session, ctx, server_name)
					tools.append(lc_tool)

			except Exception as e:
				logger.error(f"Failed to load tools from {server_name}: {e}",
							 extra={"server": server_name, "error": str(e)})
				await self._reset_transport_after_mcp_transport_error(server_name, e)

		return tools

	async def _reset_transport_after_mcp_transport_error(self, server_name: str, error: Exception) -> None:
		"""Close persistent MCP sessions after transport failures so the next request reconnects."""
		if not self._is_transport_error(error):
			logger.debug("MCP SDK error did not require transport reset",
						 extra={"server": server_name, "error_type": type(error).__name__})
			return
		try:
			await self.transport.disconnect()
			logger.warning("MCP transport reset after transport failure",
						   extra={"server": server_name, "error_type": type(error).__name__})
		except Exception as reset_error:
			logger.warning("MCP transport reset failed after transport failure",
						   extra={"server": server_name, "error_type": type(reset_error).__name__})

	def _is_transport_error(self, error: Exception) -> bool:
		return isinstance(error, (httpx.TransportError, httpx.TimeoutException, anyio.EndOfStream,
								  anyio.ClosedResourceError, anyio.BrokenResourceError,
								  ConnectionError, TimeoutError, OSError))

	async def _load_tool_definitions(self, server_name: str, session: Any,
									 ctx: BusinessContext, *, use_cache: bool) -> List[Dict[str, Any]]:
		cache_key=self._cache_key(server_name, ctx)
		cached=await self._get_cached_definitions(cache_key) if use_cache else None
		if cached is not None:
			logger.debug("Tool discovery cache hit",
						 extra={"server": server_name, "business_id": ctx.business_id,
								"domain": ctx.domain, "tier": ctx.tier, "tool_count": len(cached)})
			return cached

		result=await session.call_tool("get_available_tools",
									   {"domain": ctx.domain, "tier": ctx.tier, "business_id": ctx.business_id})
		tool_data=self._extract_tool_data(result)
		tool_definitions=list(tool_data.get("tools", []) or [])
		await self._set_cached_definitions(cache_key, tool_definitions)
		return tool_definitions

	def _cache_key(self, server_name: str, ctx: BusinessContext) -> Tuple[str, str, str, str]:
		return (server_name, ctx.business_id or "anonymous", ctx.domain or "all", ctx.tier or "free")

	async def _get_cached_definitions(self, cache_key: Tuple[str, str, str, str]) -> Optional[List[Dict[str, Any]]]:
		if self._cache_ttl_seconds <= 0 or self._cache_max_entries <= 0:
			return None
		now=time.monotonic()
		async with self._cache_lock:
			entry=self._definition_cache.get(cache_key)
			if not entry:
				return None
			expires_at, definitions=entry
			if expires_at <= now:
				self._definition_cache.pop(cache_key, None)
				return None
			self._definition_cache.move_to_end(cache_key)
			return copy.deepcopy(definitions)

	async def _set_cached_definitions(self, cache_key: Tuple[str, str, str, str],
									  definitions: List[Dict[str, Any]]) -> None:
		if self._cache_ttl_seconds <= 0 or self._cache_max_entries <= 0:
			return
		async with self._cache_lock:
			self._definition_cache[cache_key]=(time.monotonic() + self._cache_ttl_seconds,
											   copy.deepcopy(definitions))
			self._definition_cache.move_to_end(cache_key)
			while len(self._definition_cache) > self._cache_max_entries:
				self._definition_cache.popitem(last=False)

	def _extract_tool_data(self, result: Any) -> Dict[str, Any]:
		"""Extract tool data from MCP response with robust error handling."""
		if isinstance(result, dict):
			return result

		if hasattr(result, "content"):
			content=result.content
			if isinstance(content, list) and content:
				first=content[0]
				if hasattr(first, "text"):
					text=first.text
					if not text or not text.strip():
						logger.error("MCP response has empty text field",
									 extra={"content_type": type(first).__name__, "content_attrs": dir(first)})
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

		logger.warning("Unexpected MCP response type", extra={"type": type(result).__name__})
		return {"tools": []}

	def _compose_rich_description(self, tool_def: Dict[str, Any]) -> str:
		"""
		Compose a rich tool description from all available guidance fields.

		The LLM tool selector sees this description when deciding which tools to call.
		Richer descriptions = better tool selection accuracy.
		"""
		parts=[tool_def.get("description", "")]

		if tool_def.get("selection_hint"):
			parts.append(f"When to use: {tool_def['selection_hint']}")

		if tool_def.get("usage_examples"):
			examples="; ".join(tool_def["usage_examples"][:4])
			parts.append(f"Example queries: {examples}")

		if tool_def.get("similar_tools_note"):
			parts.append(f"Note: {tool_def['similar_tools_note']}")

		if tool_def.get("success_criteria"):
			parts.append(f"Good result: {tool_def['success_criteria']}")

		return "\n".join(parts)

	def _tool_metadata(self, tool_def: Dict[str, Any]) -> Dict[str, Any]:
		metadata={}
		for key in ("category", "tier", "vertical", "tags", "selection_hint", "usage_examples",
					"similar_tools_note", "output_format_hint", "success_criteria", "implementation_type", "input_schema",
					"output_schema", "input_contract", "provides", "requires", "output_artifacts",
					"timeout_class", "side_effect", "contract_role", "selection_visibility"):
			if key in tool_def:
				metadata[key]=copy.deepcopy(tool_def[key])
		metadata["name"]=tool_def.get("name", "")
		metadata["slug"]=tool_def.get("slug", "")
		return {"mcp_tool": metadata}

	def _build_tool_wrapper(self, tool_def: Dict[str, Any], session, ctx: BusinessContext,
							server_name: str) -> BaseTool:
		"""Build a LangChain tool that calls execute_tool gateway."""
		tool_name=tool_def["name"]
		description=self._compose_rich_description(tool_def)
		input_schema=tool_def.get("input_schema", {})

		args_model=self._build_args_model(tool_name, input_schema)

		async def execute_via_gateway(**kwargs) -> str:
			try:
				from shared_layer.logging import LogContext as _LogContext

				log_context=_LogContext.get_dict()
				trace_id=kwargs.pop("_mcp_trace_id", None) or log_context.get("trace_id")
				idempotency_key=kwargs.pop("_mcp_idempotency_key", None)
				session_id=log_context.get("session_id")
				query_id=log_context.get("request_id")
				result=await session.call_tool("execute_tool",
											   {"tool_name": tool_name, "arguments": kwargs, "domain": ctx.domain,
												"tier": ctx.tier, "business_id": ctx.business_id,
												"session_id": session_id, "query_id": query_id,
												"trace_id": trace_id, "idempotency_key": idempotency_key})
			except Exception as e:
				await self._reset_transport_after_mcp_transport_error(server_name, e)
				raise
			return self._format_result(result)

		def execute_sync(**kwargs) -> str:
			import asyncio
			return asyncio.run(execute_via_gateway(**kwargs))

		return StructuredTool(name=tool_name, description=description, func=execute_sync, coroutine=execute_via_gateway,
							  args_schema=args_model, tags=tool_def.get("tags") or None,
							  metadata=self._tool_metadata(tool_def))

	def _build_args_model(self, tool_name: str, input_schema: Dict[str, Any]):
		"""Build Pydantic model from JSON schema.

		All fields are made optional at the LangChain boundary so MCP remains
		the single schema-validation authority. MCP may hydrate explicit inputs
		such as document_id/document_ids into document text, but it must not
		infer missing document scope from the query.
		"""
		properties=input_schema.get("properties", {})

		fields={}
		for field_name, field_info in properties.items():
			field_type=self._json_type_to_python(field_info.get("type", "string"))
			field_desc=field_info.get("description", "")
			default=field_info.get("default")
			fields[field_name]=(Optional[field_type], Field(default=default, description=field_desc))

		model_name=f"{tool_name.title().replace('_', '')}Args"
		return create_model(model_name, **fields)

	def _json_type_to_python(self, json_type: Any) -> Any:
		"""Convert JSON Schema type to Python type."""
		type_map={"string": str, "integer": int, "number": float, "boolean": bool, "array": list, "object": dict}
		if isinstance(json_type, list):
			non_null_types=[item for item in json_type if item != "null"]
			if len(non_null_types) == 1:
				return type_map.get(non_null_types[0], Any)
			return Any
		return type_map.get(json_type, str)

	def _format_result(self, result: Any) -> str:
		"""Format MCP result for LLM consumption."""
		import json

		if hasattr(result, "content"):
			content=result.content
			if isinstance(content, list) and content:
				first=content[0]
				if hasattr(first, "text"):
					return first.text
			return str(content)

		if isinstance(result, dict):
			return json.dumps(result, indent=2)

		return str(result)
