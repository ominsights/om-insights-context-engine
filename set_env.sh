#!/usr/bin/env bash
# Context Engine service-local env loader.
#
# The tracked template is .env.example. Copy it to .env and fill local/test
# values there. This script exports .env values for commands that do not load
# dotenv automatically.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$SCRIPT_DIR/.env"

if [ ! -f "$ENV_FILE" ]; then
  echo "Missing $ENV_FILE. Copy .env.example to .env and fill local/test values." >&2
  return 1 2>/dev/null || exit 1
fi

set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a
