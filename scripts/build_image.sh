#!/bin/bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE_ROOT="$(cd "${REPO_ROOT}/.." && pwd)"
IMAGE_TAG="${1:-ominsights-context-engine:latest}"

resolve_pip_index_url() {
  if [[ -n "${PIP_INDEX_URL:-}" ]]; then
    printf '%s' "${PIP_INDEX_URL}"
    return
  fi
  if [[ -n "${PIP_EXTRA_INDEX_URL:-}" ]]; then
    printf '%s' "${PIP_EXTRA_INDEX_URL}"
    return
  fi
  python3 -m pip config get global.index-url 2>/dev/null || true
}

if ! command -v docker >/dev/null 2>&1; then
  echo "Docker CLI is required to build the Context Engine image but was not found on PATH." >&2
  exit 1
fi

if ! docker info >/dev/null 2>&1; then
  cat >&2 <<'EOF'
Docker is installed but the daemon is not reachable.

Start Docker Desktop or your Docker daemon, then rerun:
  ./scripts/build_image.sh
EOF
  exit 1
fi

PIP_INDEX="$(resolve_pip_index_url)"
if [[ -z "${PIP_INDEX}" ]]; then
  cat >&2 <<'EOF'
Missing CodeArtifact pip index.

Run:
  make setup-codeartifact

or export PIP_INDEX_URL before building the image.
EOF
  exit 1
fi

PIP_INDEX_SECRET="$(mktemp)"
trap 'rm -f "${PIP_INDEX_SECRET}"' EXIT
chmod 600 "${PIP_INDEX_SECRET}"
printf '%s' "${PIP_INDEX}" > "${PIP_INDEX_SECRET}"

docker build \
  -f "${REPO_ROOT}/Dockerfile" \
  --secret id=pip_index_url,src="${PIP_INDEX_SECRET}" \
  -t "${IMAGE_TAG}" \
  "${WORKSPACE_ROOT}"
