#!/usr/bin/env bash
# Build the current checkout; never push, start containers, or change Compose.
# Usage (from any directory): bash /path/to/concept-graphs/scripts/build-local-image.sh [image-name]
# Default tag: concept-graphs-api:<project.version from pyproject.toml>.
# Requires Docker and an existing Python with tomllib (Python 3.11+); no host installs.
# Before running: review the context and .dockerignore for private files/caches.
# .dockerignore excludes document_dump.json, uploads/, and .ruff_cache/.
# Network approval is required: --pull=false does NOT disable downloads. Docker
# may fetch a missing base image; RUN pip install uv and uv sync download packages
# (including large ML dependencies). This script does not download NLP models.
set -euo pipefail

if [[ $# -gt 1 ]]; then
  echo "Usage: $0 [image-name]" >&2
  exit 1
fi

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
image_name="${1-concept-graphs-api}"
if [[ -z "$image_name" || "$image_name" == -* || "$image_name" == *@* || "${image_name##*/}" == *:* ]]; then
  echo "Error: provide an image name without a tag or digest." >&2
  exit 1
fi

if ! command -v docker >/dev/null 2>&1; then
  echo "Error: Docker is required." >&2
  exit 1
fi

python_bin=""
for candidate in "$repo_root/.venv/bin/python" python3 python; do
  if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -B -c 'import tomllib' >/dev/null 2>&1; then
    python_bin="$candidate"
    break
  fi
done
if [[ -z "$python_bin" ]]; then
  echo "Error: an existing Python with tomllib (Python 3.11+) is required." >&2
  exit 1
fi

version="$("$python_bin" -B - "$repo_root/pyproject.toml" <<'PY'
import re
import sys
import tomllib

try:
    with open(sys.argv[1], "rb") as metadata:
        version = tomllib.load(metadata)["project"]["version"]
    if not isinstance(version, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", version):
        raise ValueError("project.version must be a nonempty valid Docker tag")
except (OSError, ValueError, KeyError, TypeError) as error:
    sys.exit(f"Error reading project version: {error}")
print(version)
PY
)"

printf '[concept-graphs] Building local image %s:%s from %s\n' "$image_name" "$version" "$repo_root"
exec docker build --pull=false --file "$repo_root/Dockerfile" --tag "$image_name:$version" "$repo_root"
