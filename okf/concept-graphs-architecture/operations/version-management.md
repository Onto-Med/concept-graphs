---
type: Operational Reference
title: Version management
description: Scripted synchronization of project, API, Docker, and README version references.
tags: [operations, versioning, release, scripts]
status: stable
generated: { by: pi-agent/gpt-5.5, at: 2026-09-01T00:00:00Z }
sources:
  - id: script
    resource: /src/scripts/set_version.py
    title: Version synchronization script
  - id: readme
    resource: /README.md
    title: README development notes
  - id: pyproject
    resource: /pyproject.toml
    title: Project version
---

# Current version

Current project/API version is `1.3.0`, synchronized in `VERSION`, `pyproject.toml`, the root package in `uv.lock`, OpenAPI and active registry-image Compose files. The canonical stack uses the user-reported published GHCR `1.3.0` image; no registry/image validation was performed for this update. Historical migration snapshots retain their original image references.

# Script

Use `src/scripts/set_version.py` to synchronize version references across project-owned files without blindly replacing dependency versions:

```bash
uv run --no-sync python -m src.scripts.set_version 1.3.0
```

Preview or check without writing:

```bash
uv run --no-sync python -m src.scripts.set_version 1.3.0 --dry-run
uv run --no-sync python -m src.scripts.set_version 1.3.0 --check
```

# Files considered by the script

The script updates or checks `VERSION`, `pyproject.toml`, `uv.lock`, `api/concept-graphs-api.yml`, README image references, Docker Compose files, and the Docker image build workflow when present.[^script]

[^script]: Version synchronization script
