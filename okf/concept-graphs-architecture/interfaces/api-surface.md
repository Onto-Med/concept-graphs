---
type: Interface
title: HTTP API surface
description: Main Flask endpoint groups and where they are implemented.
tags: [api, flask, endpoints, openapi]
status: stable
generated: { by: pi-agent/gpt-5.5, at: 2026-09-01T00:00:00Z }
sources:
  - id: readme
    resource: /README.md
    title: Project README API overview
  - id: routes
    resource: /src/api/routes/
    title: Flask route modules
  - id: qe-route
    resource: /src/api/routes/query_expansion.py
    title: Query expansion route module
  - id: openapi
    resource: /api/concept-graphs-api.yml
    title: OpenAPI specification
---

# Endpoint groups

| Group | Main endpoints | Route module |
|---|---|---|
| Pipeline | `POST /pipeline`, `GET /pipeline/configuration` | `src/api/routes/pipeline.py` |
| Artifacts | `/preprocessing/*`, `/embedding/*`, `/clustering/*`, `/graph/*` | `src/api/routes/artifacts.py` |
| Graph documents | `POST /graph/document/add`, `GET /graph/document/add/status`, `DELETE /graph/document/{document_id}` | `src/api/routes/graph_documents.py` |
| Processes | `GET /processes`, `GET /status`, stop/delete endpoints | `src/api/routes/processes.py` |
| Status | `POST /status/document-server`, `GET /status/rag` | `src/api/routes/status.py` |
| RAG | `POST /rag/init`, `GET/POST /rag/question` | `src/api/routes/rag.py` |
| Query expansion | `GET /query-expansion/profiles`, `GET /query-expansion/profiles/{profile_name}`, `POST /query-expansion` | `src/api/routes/query_expansion.py`; profile metadata includes category defaults, applicable backend-neutral semantic relation metadata, and default relation IDs |
| Static docs | `/`, `/openapi`, static assets | `src/api/routes/static.py` |

# Request conventions

Most corpus-bound endpoints use `process` as a query parameter, normalized through common parsing helpers. Pipeline requests accept JSON or multipart form data. RAG, graph-document addition, and query expansion expect JSON bodies for their main operations. Query expansion can receive provider API keys from auth/API-key headers rather than the JSON body.[^readme]

# Response conventions

Route modules use `src/api/responses.py` for HTTP status enum values and service helpers under `src/api/services/` for response payloads.

Each process returned by `GET /processes` or `GET /status?process=...` retains its existing `name` and `status` fields and includes top-level `input` from its validated durable `input.json`: `{kind: "server", dataSourceId, index}` or `{kind: "zip", uploadId}`. Missing or invalid bindings yield `input: null` without hiding status. These reads do not infer or persist bindings or verify downstream graph existence.

# RAG question/status contract

`GET /rag/question?process=...&q=...` uses corpus scope, without a body. POST requires modern `{scope: corpus|documents, documentReferences?: [...]}` with strict conditional validation and forbidden extras/legacy IDs/request limits. Documents references are exact `(dataSourceId, concrete index, documentId)` tuples, not display IDs or aliases; empty arrays are no sources, not unrestricted. Local body/reference/result bounds are 4 MiB/10000/15. Success is typed `answer`, `scope`, `retrievalOutcome` (`sources_found|no_sources`) and per-passage `citations`, never JSON-string `info`. Empty usable sources skip the LLM. Question errors are safe objects `{code,message}` with 400/404/409/413/500 statuses. `/rag/init` acknowledgments remain JSON strings.

`/status/rag` always includes required boolean `supportsExactDocumentScope`, false for unknown processes. This attests local verified v2 format/settings/provenance/binding enforcement only, not current user authorization or end-to-end forwarding. The trusted backend must aggregate those separately. Readiness is revalidated before question prompting. Old/mixed indices require an operator-approved explicit RAG-only rebuild; no migration or count-only adoption. See [RAG package](/modules/rag.md) for official DSL source and version-specific interoperability limits.

# OpenAPI

The OpenAPI specification is kept at `api/concept-graphs-api.yml` and served through the static/docs routes. Tests include OpenAPI/Flask route parity checks.[^openapi]

[^readme]: Project README API overview
[^openapi]: OpenAPI specification
