# context_engine/adapters/mcp_server/tool_executor.py
import asyncio
import json
from typing import Any, Dict, List, Optional

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool

from context_engine.cache.tool.mcp_tool_cache import MCPToolCache
from context_engine.adapters.mcp_server.protocols import ToolExecutor
from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("mcp-client")

# Default timeout for tool execution (30 seconds)
DEFAULT_TOOL_TIMEOUT=30.0


class ToolInvoker(ToolExecutor):
	"""
	Parallel tool executor with per-tool caching and timeout.
	
	All selected tools run concurrently via asyncio.gather.
	Each tool is isolated — a timeout or failure in one doesn't affect others.
	Results are returned in the same order as tool_calls for deterministic behavior.
	"""
	
	def __init__(self, tool_cache: Optional[MCPToolCache] = None, timeout: float = DEFAULT_TOOL_TIMEOUT):
		self.tool_cache=tool_cache
		self.timeout=timeout
	
	async def execute(self, tool_calls: List[Dict[str, Any]], tools: List[BaseTool], *,
					  config: Dict[str, Any] | None = None, **kwargs: Any, ) -> List[ToolMessage]:
		"""
		Execute tool calls in parallel.
		
		All selected tools run concurrently via asyncio.gather.
		Each tool has its own timeout — a slow tool doesn't block others.
		Results are returned in the same order as tool_calls.
		"""
		tool_map={tool.name: tool for tool in tools}
		business_id=kwargs.get("business_id")
		user_id=kwargs.get("user_id")
		timeout_override=kwargs.get("timeout_override")
		idempotency_key=kwargs.get("idempotency_key")
		
		if not tool_calls:
			return []
		
		# Execute all tools concurrently
		tasks=[self._execute_single_tool(tc, tool_map, config, business_id, timeout_override=timeout_override,
										  idempotency_key=idempotency_key, user_id=user_id)
			   for tc in tool_calls]
		results=await asyncio.gather(*tasks, return_exceptions=False)
		
		return list(results)
	
	async def _execute_single_tool(self, tool_call: Dict[str, Any], tool_map: Dict[str, BaseTool],
								   config: Dict[str, Any] | None, business_id: Optional[str],
								   timeout_override: Optional[float] = None,
								   idempotency_key: Optional[str] = None,
								   user_id: Optional[str] = None, ) -> ToolMessage:
		"""
		Execute a single tool call with caching and timeout.
		
		Isolated per-tool: failures in one tool don't affect others.
		Returns a ToolMessage in all cases (success, timeout, error).
		"""
		tool_name=tool_call["name"]
		tool_function=tool_map.get(tool_name)
		timeout=float(timeout_override) if timeout_override is not None else self.timeout
		
		if not tool_function:
			logger.error(f"Tool not found: {tool_name}", extra={"business_id": business_id, "tool_name": tool_name})
			return ToolMessage(content=f"Tool '{tool_name}' is not available.", tool_call_id=tool_call["id"],
							   name=tool_name, )
		
		arguments: Dict[str, Any]=dict(tool_call.get("args") or {})
		if idempotency_key:
			arguments.setdefault("_mcp_idempotency_key", str(idempotency_key))
		has_runtime_artifacts=bool(arguments.get("_artifact_context_meta"))
		has_private_execution_metadata=has_runtime_artifacts or bool(arguments.get("_mcp_idempotency_key"))
		cache_arguments=self._cache_arguments(arguments)
		
		# Check cache
		if self.tool_cache and not has_runtime_artifacts:
			try:
				cached_result=await self.tool_cache.get_tool_result(
					tool_name, cache_arguments, business_id=business_id, user_id=user_id)
				if cached_result is not None:
					logger.info(f"Using cached result for tool {tool_name}", extra={"business_id": business_id})
					content=self._tool_message_content(cached_result)
					return ToolMessage(content=content, tool_call_id=tool_call["id"], name=tool_name)
			except Exception as e:
				logger.warning(f"Tool cache read failed for {tool_name}: {e}", extra={"business_id": business_id})
		
		# Execute with timeout
		# Ensure trace_id is in the config metadata so the MCP server can correlate logs.
		# For the active_tools path, config is None — build it here from LogContext.
		from shared_layer.logging import LogContext as _LogCtx
		trace_id = _LogCtx.get_dict().get("trace_id")
		if trace_id:
			if config is None:
				config = {"metadata": {"trace_id": trace_id}}
			else:
				cfg = dict(config)
				md = dict(cfg.get("metadata") or {})
				md.setdefault("trace_id", trace_id)
				cfg["metadata"] = md
				config = cfg

		invoke_kwargs: Dict[str, Any] = {}
		if config is not None:
			invoke_kwargs["config"] = config
		
		try:
			if has_private_execution_metadata:
				coroutine=getattr(tool_function, "coroutine", None)
				if coroutine is None:
					raise RuntimeError(f"Tool '{tool_name}' cannot receive private execution metadata without a raw coroutine")
				if trace_id:
					arguments.setdefault("_mcp_trace_id", trace_id)
				# Runtime artifacts are private CE-injected inputs. Calling the
				# StructuredTool coroutine directly preserves them while keeping
				# normal LLM/user-selected calls on LangChain schema validation.
				result=await asyncio.wait_for(coroutine(**arguments), timeout=timeout)
			else:
				result=await asyncio.wait_for(tool_function.ainvoke(arguments, **invoke_kwargs), timeout=timeout, )
			content=self._tool_message_content(result)
			
			# Cache only genuinely successful results. MCP gateway errors are
			# returned as structured payloads, and caching them would poison
			# future semantic lookups for the same query family.
			if self.tool_cache and not has_runtime_artifacts and self._is_cacheable_result(result):
				try:
					await self.tool_cache.set_tool_result(
						tool_name, cache_arguments, result, business_id=business_id, user_id=user_id)
				except Exception as e:
					logger.warning(f"Tool cache write failed for {tool_name}: {e}", extra={"business_id": business_id})
			
			return ToolMessage(content=content, tool_call_id=tool_call["id"], name=tool_name)
		
		except asyncio.TimeoutError:
			logger.error(f"Tool execution timed out for {tool_name} after {timeout}s",
						 extra={"business_id": business_id, "tool_name": tool_name})
			return ToolMessage(content=self._tool_failure_content(
					tool_name=tool_name,
					status="timeout",
					error_code="TOOL_EXECUTION_TIMEOUT",
					message=f"Tool '{tool_name}' timed out after {timeout}s",
					timeout_seconds=timeout,
				),
							   tool_call_id=tool_call["id"], name=tool_name, )
		except Exception as e:
			logger.error(f"Tool execution failed for {tool_name}: {e}",
						 extra={"business_id": business_id, "tool_name": tool_name})
			return ToolMessage(content=self._tool_failure_content(
					tool_name=tool_name,
					status="error",
					error_code="TOOL_EXECUTION_FAILED",
					message=f"Tool '{tool_name}' failed: {str(e)}",
					error_type=type(e).__name__,
				), tool_call_id=tool_call["id"],
							   name=tool_name, )

	@staticmethod
	def _cache_arguments(arguments: Dict[str, Any]) -> Dict[str, Any]:
		"""Remove transport-only metadata from tool cache keys."""
		return {k: v for k, v in arguments.items() if not str(k).startswith("_mcp_")}

	@staticmethod
	def _tool_message_content(result: Any) -> str:
		"""Serialize structured results as JSON so downstream prompt guards can parse them."""
		if isinstance(result, str):
			return result
		try:
			return json.dumps(result, ensure_ascii=False, default=str)
		except (TypeError, ValueError):
			return str(result)

	@staticmethod
	def _tool_failure_content(
		*,
		tool_name: str,
		status: str,
		error_code: str,
		message: str,
		timeout_seconds: float | None = None,
		error_type: str | None = None,
	) -> str:
		payload: dict[str, Any] = {
			"success": False,
			"status": status,
			"error_code": error_code,
			"message": message,
			"tool_name": tool_name,
		}
		if timeout_seconds is not None:
			payload["timeout_seconds"] = timeout_seconds
		if error_type:
			payload["error_type"] = error_type
		return json.dumps(payload, ensure_ascii=False, default=str)

	@staticmethod
	def _is_cacheable_result(result: Any) -> bool:
		"""Only cache successful MCP payloads or non-empty plain-text results."""
		if result is None:
			return False
		if isinstance(result, str):
			try:
				parsed = json.loads(result)
			except json.JSONDecodeError:
				return bool(result.strip())
		else:
			parsed = result

		if isinstance(parsed, dict):
			if parsed.get("success") is False:
				return False
			error_text = parsed.get("error")
			if error_text:
				return False
		return True
