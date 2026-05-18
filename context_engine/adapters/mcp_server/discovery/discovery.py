"""Tool discovery delegate for MCPServerToolStageAdapter."""

import asyncio

from context_engine.adapters.mcp_server.models import BusinessContext
from context_engine.adapters.mcp_server.delegates import ToolStageDelegate
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("mcp-client")


class ToolDiscovery(ToolStageDelegate):
	async def discover_available_tools(self, **kwargs):
		return await self._discover_available_tools(**kwargs)

	async def _discover_available_tools(self, *, business_id: str, domain: str, tier: str, active_tools,
									   policy, deadline: float, warnings: list[dict]) -> tuple[list, object | None]:
		"""Load tools through MCP, apply policy, and return an early fail-open result when needed."""
		business_context = BusinessContext(business_id=business_id, domain=domain, tier=tier)
		discovery_timeout = self._bounded_timeout(deadline, self.tool_discovery_timeout_seconds, min_required=0.25)
		if discovery_timeout is None:
			warnings.append(self._stage_warning(
				"TOOL_DISCOVERY_SKIPPED",
				"Tool discovery skipped because the request deadline was nearly exhausted",
				"tool_discovery",
			))
			return [], self._empty_stage_result(warnings)

		try:
			tools = await self._load_tools_with_reconnect(
				business_context=business_context,
				use_cache=not bool(active_tools),
				deadline=deadline,
				discovery_timeout=discovery_timeout,
				warnings=warnings,
			)
		except asyncio.TimeoutError:
			warnings.append(self._stage_warning(
				"TOOL_DISCOVERY_TIMEOUT",
				f"Tool discovery timed out after {discovery_timeout:.1f}s",
				"tool_discovery",
			))
			return [], self._empty_stage_result(warnings)

		tools = self._filter_tools_by_policy(tools, policy)
		logger.info(
			"Tools loaded for business",
			extra={
				"business_id": business_id,
				"domain": domain,
				"tier": tier,
				"tool_count": len(tools),
				"tool_names": [getattr(t, "name", "unknown") for t in tools],
			},
		)

		if not tools:
			warnings.append(self._stage_warning(
				"NO_TOOLS_AVAILABLE",
				"No tools were available for this request context",
				"tool_discovery",
			))
			return [], self._empty_stage_result(warnings)

		return tools, None

	@staticmethod
	def _filter_tools_by_policy(tools: list, policy) -> list:
		if not policy:
			return tools
		filtered = tools
		if policy.allowed_tools is not None:
			allowed = set(policy.allowed_tools)
			filtered = [t for t in filtered if getattr(t, "name", "") in allowed]
		if policy.blocked_tools:
			blocked = set(policy.blocked_tools)
			filtered = [t for t in filtered if getattr(t, "name", "") not in blocked]
		return filtered

	async def _load_tools_with_reconnect(self, *, business_context: BusinessContext, use_cache: bool,
										 deadline: float, discovery_timeout: float,
										 warnings: list[dict]) -> list:
		"""Load tool definitions, resetting a stale persistent MCP session once.

		Streamable HTTP sessions can become stale after an MCP process restart.
		Without a reset, the first post-restart request may hit the discovery
		deadline and degrade into a no-tool LLM answer. A single bounded retry
		preserves the synchronous envelope while making restarts survivable.
		"""
		try:
			return await asyncio.wait_for(
				self.tool_loader.load(business_context, use_cache=use_cache),
				timeout=discovery_timeout,
			)
		except asyncio.TimeoutError:
			retry_timeout = self._bounded_timeout(deadline, discovery_timeout, min_required=0.25)
			if retry_timeout is None:
				raise
			warnings.append({
				"code": "TOOL_DISCOVERY_RETRY",
				"message": "Tool discovery timed out once; reset MCP transport and retried",
				"stage": "tool_discovery",
				"severity": "warning",
			})
			try:
				await self.transport.disconnect()
			except Exception as reset_error:
				logger.warning(
					"MCP transport reset failed before discovery retry",
					extra={"error": str(reset_error), "business_id": business_context.business_id},
				)
				raise
			await self.transport.connect()
			return await asyncio.wait_for(
				self.tool_loader.load(business_context, use_cache=False),
				timeout=retry_timeout,
			)
