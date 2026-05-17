"""Shared Business Service HTTP transport for narrow CE adapters."""

from typing import Any, Dict, Optional

import httpx

from shared_layer.logging import LogContext, TRACE_ID_HEADER

_INTERNAL_SERVICE_KEY_HEADER = "X-Internal-Service-Key"


class BusinessServiceTransport:
	"""Owns Business Service HTTP mechanics: base URL, auth, trace, and timeout."""

	def __init__(self, *, base_url: str, internal_service_api_key: str = "", default_timeout: float = 2.0) -> None:
		self.base_url = (base_url or "http://localhost:8005").rstrip("/")
		self.internal_service_api_key = (internal_service_api_key or "").strip()
		self.default_timeout = float(default_timeout or 2.0)

	async def post_json(
		self,
		path: str,
		*,
		payload: Dict[str, Any],
		timeout: Optional[float] = None,
	) -> httpx.Response:
		"""POST JSON to Business Service with standard CE internal headers."""
		url = f"{self.base_url}/{path.lstrip('/')}"
		async with httpx.AsyncClient(timeout=timeout or self.default_timeout) as client:
			return await client.post(url, json=payload, headers=self.outbound_headers())

	def outbound_headers(self) -> Dict[str, str]:
		"""Build outbound headers for CE -> Business Service internal calls."""
		headers: Dict[str, str] = {}
		trace_id = LogContext.get_dict().get("trace_id")
		if trace_id:
			headers[TRACE_ID_HEADER] = trace_id
		if self.internal_service_api_key:
			headers[_INTERNAL_SERVICE_KEY_HEADER] = self.internal_service_api_key
		return headers
