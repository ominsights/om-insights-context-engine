#!/bin/bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE_ROOT="$(cd "${REPO_ROOT}/.." && pwd)"
IMAGE_TAG="${1:-ominsights-context-engine:latest}"

docker build \
  -f "${REPO_ROOT}/Dockerfile" \
  -t "${IMAGE_TAG}" \
  "${WORKSPACE_ROOT}"
