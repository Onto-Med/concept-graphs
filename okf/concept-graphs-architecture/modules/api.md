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

`GET /status/rag?process=<process>` is the RAG readiness endpoint. A registered component returns HTTP 200 with `active`, required `supportsExactDocumentScope`, `name`, `error`, `initializing`, `vectorstore_filled`, `vectorstore_index`, and `vectorstore_document_count`. `active` requires the ready flag and currently matching v2 completion/count/settings/binding evidence. Exact scope additionally requires valid persisted server binding and exact-provenance format; it attests local enforcement, not caller authorization or downstream forwarding. Unknown processes return HTTP 404 with `active: false`, `supportsExactDocumentScope: false`, `name`, and `error`. Store-inspection errors are sanitized, not raw exceptions. Persistent indices alone do not register a component after restart. `/openapi` is not a readiness check.

Filling loads DATA, splits chunk groups, prepares chunks, records the expected document count, calls `add_chunks`, logs `Submitted ...`, checks exact document-count equality and unchanged source/store identity, atomically records completion, then logs `Finished RAG indexing ... vectorstore_filled=True document_count=...` and marks ready. `Prepared ...` alone is not completion. The Marqo adapter now validates batch and per-item responses before `Submitted ...` is logged (64-item SDK batches unchanged). Rejected or ambiguous responses produce a safe aggregate error. Once an attempt has invalidated evidence for force/indexing, subsequent failures leave durable failed/incomplete state. Non-force refusals or provider-construction failures without indexing preserve the existing marker byte-for-byte, while keeping the requested component inactive. Failures clear readiness/initializing and store a sanitized error identifying the stage, exception class, optional numeric status code, allowlisted SDK error code, and bounded `cause_classes`/numeric `errno` metadata when available; raw SDK exception text is omitted. Existing shared formatter consumers receive the same safe metadata without new public response fields. SDK timeout/communication exceptions can have a synthetic status code (500), not a received HTTP response status. The status schema now includes required local exact-scope capability. Any count mismatch (including delayed visibility) fails safely without polling or automatic retry. Explicit force invalidates the old ready flag/marker before store construction or reset; resetting occurs once in the worker, using selected settings. A local lock serializes guard/registration/start, and the thread is registered before start. This is single-API-process coordination, not distributed job locking.

# Strict RAG question contract

GET uses corpus scope and rejects bodies/content types; POST requires a JSON object with `scope` (`corpus` or `documents`). Documents requires present non-null `documentReferences`; corpus forbids that property even null/empty. Pydantic v2 forbids extras and malformed references; duplicate JSON keys, legacy ID fields/request limits and unknown/repeated restriction query arguments fail 400. Identity strings remain exact, never trimmed. Local bounds: 4 MiB body (413), 10000 submitted references (400), 15 retrieved passages. Nonblank q is required; the existing question query alias remains, but conflicting q/question is rejected.

Question success is typed `{answer, scope, retrievalOutcome, citations}`. Empty allowlists/no usable passages return localized `no_sources`, citations `[]`, with no LLM; empty allowlists also skip retrieval. Each returned/context passage must have validated flat provenance/key, and restricted passages must match the exact allowlist. Compatible unindexed references are normal empty intersections, not per-document failures; concrete indices are not compared to a configured alias. No ES lookup or expensive corpus scan occurs per question. Question errors use `{code:int,message:string}`: 400 invalid input, 404 unknown process, 409 existing/unready or incompatible binding/provenance/index/retrieval, 413 payload too large, 500 prompt/provider failure. No successful error answers or JSON-string `info` remain. Initialization acknowledgment strings remain unchanged.

See [RAG package](/modules/rag.md) for v2 rebuild boundaries, official filter grammar evidence/version caveats and trusted-integration authorization obligations. No CG authentication/token/scope RPC was introduced.

# Design notes

The API layer generally delegates long-running or domain-heavy work to [Pipeline package](/modules/pipeline.md), [Core package](/modules/core.md), [RAG package](/modules/rag.md), [Query expansion package](/modules/query-expansion.md), and [Storage package](/modules/storage.md). Route functions should stay thin and should preserve the app-factory/context pattern.
