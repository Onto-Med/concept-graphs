#!/usr/bin/env bash
# Build the current checkout; never push, start containers, or change Compose.
# Usage (from any directory): bash /path/to/concept-graphs/scripts/build-local-image.sh [--lean] [image-name]
# Default tag: concept-graphs-api:<project.version from pyproject.toml>; --lean adds -lean.
# Requires Docker and an existing Python with tomllib (Python 3.11+); no host installs.
# Before running: review the context and .dockerignore for private files/caches.
# .dockerignore excludes document_dump.json, uploads/, and .ruff_cache/.
# Network approval is required: --pull=false does NOT disable downloads. Docker
# may fetch a missing base image; both Dockerfiles install uv. The standard build
# installs large ML dependencies; --lean defers dependencies/models to runtime.
set -euo pipefail

usage() {
  printf 'Usage: %s [--lean] [image-name]\n' "$0"
  printf '%s\n' \
    '  Default: Dockerfile -> concept-graphs-api:<project.version>' \
    '  --lean: Dockerfile-runtime-download -> concept-graphs-api:<project.version>-lean' \
    '  image-name: optional replacement name, without tag or digest; flags may precede or follow it.' \
    '  -h, --help: show this help without building.' \
    'Builds only; never starts containers or creates/mounts persistent volumes.' \
    'Lean defers dependencies/models to startup, not CPU-only or reduced total disk usage.' \
    'For persistent venv/cache/results/uploads runtime usage, see README.md (Docker).'
}

lean=false
image_name="concept-graphs-api"
image_name_set=false
for arg in "$@"; do
  case "$arg" in
    --lean) lean=true ;;
    -h|--help) usage; exit 0 ;;
    -*) echo "Error: unknown option: $arg" >&2; usage >&2; exit 1 ;;
    *)
      if [[ "$image_name_set" == true ]]; then
        echo "Error: provide at most one image name." >&2
        usage >&2
        exit 1
      fi
      image_name="$arg"
      image_name_set=true
      ;;
  esac
done

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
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

dockerfile="$repo_root/Dockerfile"
if [[ "$lean" == true ]]; then
  dockerfile="$repo_root/Dockerfile-runtime-download"
  version="${version}-lean"
  echo '[concept-graphs] Lean: dependencies/models are deferred to startup; total disk usage is not reduced.'
  echo '[concept-graphs] Persistent volumes are runtime-only; see README.md for the Compose image override (--pull never).'
fi
if [[ ${#version} -gt 128 ]]; then
  echo "Error: resulting Docker tag exceeds 128 characters." >&2
  exit 1
fi

printf '[concept-graphs] Building local image %s:%s from %s\n' "$image_name" "$version" "$repo_root"
exec docker build --pull=false --file "$dockerfile" --tag "$image_name:$version" "$repo_root"
