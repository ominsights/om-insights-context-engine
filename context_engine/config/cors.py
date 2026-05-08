"""CORS settings for public Context Engine endpoints."""

from __future__ import annotations

import os


def _is_local_environment() -> bool:
	environment = os.getenv("ENVIRONMENT", "local").strip().lower()
	return environment in {"local", "dev", "development", "test", "testing"}


def _default_allowed_origins() -> tuple[str, ...]:
	if _is_local_environment():
		return ("*",)
	return ()


def _parse_csv_env(name: str, default: tuple[str, ...]) -> list[str]:
	value = os.getenv(name, "")
	if not value.strip():
		return list(default)
	return [item.strip() for item in value.split(",") if item.strip()]


DEFAULT_ALLOWED_ORIGINS = _default_allowed_origins()
DEFAULT_ALLOWED_METHODS = ("GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS")
DEFAULT_ALLOWED_HEADERS = ("authorization", "content-type", "x-api-key")
DEFAULT_EXPOSE_HEADERS = ("x-trace-id",)

ALLOWED_ORIGINS = _parse_csv_env("CORS_ALLOWED_ORIGINS", DEFAULT_ALLOWED_ORIGINS)
ALLOWED_METHODS = _parse_csv_env("CORS_ALLOWED_METHODS", DEFAULT_ALLOWED_METHODS)
ALLOWED_HEADERS = _parse_csv_env("CORS_ALLOWED_HEADERS", DEFAULT_ALLOWED_HEADERS)
EXPOSE_HEADERS = _parse_csv_env("CORS_EXPOSE_HEADERS", DEFAULT_EXPOSE_HEADERS)
ALLOW_CREDENTIALS = os.getenv("CORS_ALLOW_CREDENTIALS", "false").lower() in {"1", "true", "yes"}
MAX_AGE_SECONDS = int(os.getenv("CORS_MAX_AGE_SECONDS", "86400"))


def build_preflight_headers(origin: str | None) -> dict[str, str]:
	"""Build explicit preflight headers for OPTIONS fallback handling."""
	headers = {
		"Access-Control-Allow-Methods": ", ".join(ALLOWED_METHODS),
		"Access-Control-Allow-Headers": ", ".join(ALLOWED_HEADERS),
		"Access-Control-Max-Age": str(MAX_AGE_SECONDS),
	}

	if ALLOW_CREDENTIALS:
		headers["Access-Control-Allow-Credentials"] = "true"

	if "*" in ALLOWED_ORIGINS and not ALLOW_CREDENTIALS:
		headers["Access-Control-Allow-Origin"] = "*"
	elif origin and ("*" in ALLOWED_ORIGINS or origin in ALLOWED_ORIGINS):
		headers["Access-Control-Allow-Origin"] = origin
		headers["Vary"] = "Origin"
	elif ALLOWED_ORIGINS:
		headers["Access-Control-Allow-Origin"] = ALLOWED_ORIGINS[0]
		headers["Vary"] = "Origin"

	return headers
