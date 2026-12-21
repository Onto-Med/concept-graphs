---
type: Module
title: src.api package
description: Flask API layer containing context, routes, request parsing, services, and pipeline-route support.
tags: [module, api, flask]
status: stable
generated: { by: pi-agent/gpt-5.5, at: 2026-09-01T00:00:00Z }
sources:
  - id: context
    resource: /src/api/context.py
    title: API runtime context
  - id: routes
    resource: /src/api/routes/
    title: API route modules
  - id: services
    resource: /src/api/services/
    title: API service modules
  - id: pipeline-support
    resource: /src/api/pipeline_support/
    title: Pipeline support modules
---

# Responsibility

`src.api` is the HTTP boundary of the application. It keeps Flask-specific routing, request parsing, response shaping, and route-level orchestration separate from domain logic.

# Internal structure

* `context.py` defines grouped runtime state dataclasses. See [Runtime architecture](/runtime.md).
* `routes/` contains Blueprint factory modules for each endpoint group, including the merged `query_expansion.py` route for `POST /query-expansion`. See [API surface](/interfaces/api-surface.md).
* `request_parsing.py` defines simple request data classes and JSON parsers for pipeline, document addition, and RAG configuration.
* `responses.py` defines HTTP status values.
* `services/` contains route-adjacent business helpers for artifacts, configuration loading, document-server checks, pipeline query params, process deletion, and RAG vector-store initialization.
* `pipeline_support/` decomposes `POST /pipeline` into parsing, vector-store normalization, document-server loading, step preparation, and thread/response handling.

# RAG initialization and readiness contract

`POST /rag/init?process=<process>&force=false` registers an in-memory per-process `ActiveRAG` (chatter/prompt plus vector store). It returns `application/json` **string values**: HTTP 200 `Starting initializing RAG component.` when asynchronous filling starts, HTTP 200 `Initialized RAG component.` only when durable completion evidence matches the existing store, DATA artifact stats, splitter config, and exact chunk document count, or HTTP 202 with a wait message when the recorded thread is actually alive. A finished failed thread does not block a new explicit attempt on an empty index. Nonempty legacy/partial/unverified indexes return HTTP 409 with a JSON string explaining the explicit force/rebuild decision; the request does not reset or upsert. These are not object-shaped readiness responses. Parse/config/content-type failures likewise return JSON strings (HTTP 400).

`GET /status/rag?process=<process>` is the RAG readiness endpoint. A registered component returns HTTP 200 with `active`, `name`, `error`, `initializing`, `vectorstore_filled`, `vectorstore_index`, and `vectorstore_document_count`. `active` requires both the in-memory ready flag (granted only after verified completion/reuse) and a nonempty vector store; store inspection failure makes it false with an error. An absent in-memory registration returns HTTP 404 with only `active: false`, `name`, and `error`; an existing persistent vector index alone does not register a component after restart. `/openapi` (used by the GUI connection check) is not a RAG readiness check.

Filling loads DATA, splits chunk groups, prepares chunks, records the expected document count, calls `add_chunks`, logs `Submitted ...`, checks exact document-count equality and unchanged source/store identity, atomically records completion, then logs `Finished RAG indexing ... vectorstore_filled=True document_count=...` and marks ready. `Prepared ...` alone is not completion. The Marqo adapter now validates batch and per-item responses before `Submitted ...` is logged (64-item SDK batches unchanged). Rejected or ambiguous responses produce a safe aggregate error. Once an attempt has invalidated evidence for force/indexing, subsequent failures leave durable failed/incomplete state. Non-force refusals or provider-construction failures without indexing preserve the existing marker byte-for-byte, while keeping the requested component inactive. Failures clear readiness/initializing and store a sanitized error identifying the stage, exception class, optional numeric status code, and allowlisted SDK error code; raw SDK exception text is omitted. SDK timeout/communication exceptions can have a synthetic status code (500), not a received HTTP response status. The status schema is unchanged. Any count mismatch (including delayed visibility) fails safely without polling or automatic retry. Explicit force invalidates the old ready flag/marker before store construction or reset; resetting occurs once in the worker, using selected settings. A local lock serializes guard/registration/start, and the thread is registered before start. This is single-API-process coordination, not distributed job locking.

# Design notes

The API layer generally delegates long-running or domain-heavy work to [Pipeline package](/modules/pipeline.md), [Core package](/modules/core.md), [RAG package](/modules/rag.md), [Query expansion package](/modules/query-expansion.md), and [Storage package](/modules/storage.md). Route functions should stay thin and should preserve the app-factory/context pattern.
