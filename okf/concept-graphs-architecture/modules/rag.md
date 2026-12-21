---
type: Module
title: src.rag package
description: Retrieval-augmented generation over process-scoped document chunks.
tags: [module, rag, llm, marqo, langchain]
status: stable
generated: { by: pi-agent/gpt-5.5, at: 2026-09-01T00:00:00Z }
sources:
  - id: rag
    resource: /src/rag/rag.py
    title: RAG orchestration class
  - id: routes
    resource: /src/api/routes/rag.py
    title: RAG routes
  - id: rag-vectorstore
    resource: /src/api/services/rag_vectorstore.py
    title: RAG vector-store service
  - id: chatters
    resource: /src/rag/chatters/
    title: Chatter implementations
  - id: stores
    resource: /src/rag/embedding_stores/
    title: Chunk embedding stores
  - id: prompts
    resource: /src/rag/prompts.py
    title: RAG prompt profile loader
---

# Responsibility

`src.rag` provides question answering over retrieved document chunks. It is optional and process-scoped: each corpus/process can have one active RAG component stored in `RagContext.active_by_process`.

# Main class

`RAG` composes three pieces:

1. a `Chatter` implementation or import path,
2. a prompt template resolved from file-based profiles or request overrides, and
3. retrieved source documents converted into LangChain `Document` objects.

`build_and_invoke()` runs the prompt/chatter chain and returns `(success, answer_or_error)`.[^rag]

# API flow

`POST /rag/init` parses RAG config, creates or reuses a Marqo-backed chunk vector store named `<process>_rag`, initializes the configured chatter, resolves a prompt profile, and starts a background fill task when the chunk store is empty or force-reinitialized.[^routes]

The fill service uses `FactoryLoader.with_active_objects(..., StepsName.DATA)`: an existing process DATA cache entry wins over disk. Processed spaCy documents must therefore remain hydrated after preprocessing persistence. The splitter consumes their `.text` and metadata/offset extensions; it does not read raw input dictionaries' `content` fields. Chunk records sent to the store use `text`.

The Marqo chunk adapter validates every `add_documents` result, including dict responses and nested client/server batch lists. Every requested chunk needs an explicit successful item status; missing, inconsistent, partial-failure, or batch-error responses fail closed. It retains SDK batching at 64 and its existing request arguments/return contract. Failures expose only aggregate counts, numeric HTTP statuses, and allowlisted public error codes (no messages, document IDs/text, vectors, or credentials). The fill service catches submission/verification exceptions, marks `ready=false`, `initializing=false`, and records a safe error rather than logging successful submission or leaving readiness stuck. Generic diagnostics identify the submission/verification stage, sanitized exception class, optional numeric status and allowlisted SDK error code, never raw exception text. A stored partial batch can therefore coexist with `active=false`; vector counts can exceed document counts due to server-side text splitting and do not establish ingestion completion. Other chunk-store implementations must explicitly opt in to confirmed per-item acceptance and implement document-count and stable completion-identity methods; unsupported stores fail closed rather than manufacturing completion evidence.

A successful bulk response and complete stored data are separate checks: completion now requires every chunk confirmed and `document_count == expected_count > 0`, not merely a nonempty index or a vector count. `src/rag/index_state.py` atomically persists incomplete/failed/complete evidence under the process directory. Identity binds endpoint/index, selected and actual settings, splitter config, and DATA pickle/DocBin size/mtime_ns without deserializing artifacts or persisting their content or credentials. Source/settings changes during filling refuse completion.

Cached Marqo SDK 3.18.0 sends client batches with `refresh=false`; its inspected batch method contains no final refresh call despite a comment suggesting one. A visibility delay fails safely on count mismatch; no polling/automatic retry or timeout change is added. Thread guards use actual liveness. An empty failed attempt can be explicitly retried normally without resetting the index. A nonempty partial or legacy index lacking matching completion evidence is refused with HTTP 409, including after API restart. Only an explicit caller-requested force rebuild invalidates old readiness/evidence and resets once; this code change does not authorize an operator to execute such a destructive request.

`GET/POST /rag/question` requires a ready active RAG component. It retrieves chunks for the question, optionally filters by document ids, extracts highlighted source text, invokes the RAG chain, and returns an answer plus source metadata JSON.[^routes]

# SDK timeout and partial-ingestion limits

Cached Marqo SDK 3.18.0 `Client` has no `timeout` constructor argument. It creates `Config(timeout=None)` and passes this unchanged to Requests; the current chunk-store code only supplies `Client(url=...)`. Thus this source has no configured SDK connect/read deadline. `Config.timeout` is annotated `Optional[int]` but forwarded without conversion; Requests accepts seconds as a number or `(connect_seconds, read_seconds)`, not milliseconds or `timedelta`. A future explicit configuration would need an approved application change to set the client's config; neither `Client(timeout=...)` nor a RAG `vectorstore_server.timeout` knob currently exists. No timeout change is made based on partial-index evidence alone.

The SDK submits client batches sequentially. An exception while awaiting, decoding or processing the first response prevents later batches from being sent; server-side work may still complete after a client disconnect. A single completed document POST and a 64-document index do not prove that the second batch failed or that a timeout occurred. Safe exception metadata is needed. Nonempty indexes no longer bypass durable completion checks after failed-thread state is lost. Remaining limits: fingerprints use file stats rather than content hashes, and external same-count document replacement/recreation with identical settings is not detectable. In-memory-only DATA mutations without artifact changes are likewise outside that fingerprint. Local locking assumes one API process coordinates a process/index; it is not a distributed lease.

# Prompt profiles

`src/rag/prompts.py` resolves prompt profiles from `conf/rag/localization/<profile>.yml`, falling back to built-in English/German prompts. The request `prompt_template` can select a `profile`, provide a direct `template`, or use the older inline `templates`/`input_variables` shape. See [Prompt profiles](/operations/prompt-profiles.md).

# Extension points

* `src/rag/chatters/base.py` defines the chatter abstraction.
* `src/rag/chatters/blablador.py` and `ollama.py` provide concrete chatters; `BlabladorChatter` forwards provider-specific `extra_body` options to `ChatOpenAI`.
* `src/rag/embedding_stores/base.py` and `marqo.py` define chunk vector-store behavior.
* `src/rag/text_splitters.py` converts preprocessed spaCy documents into chunks.

[^rag]: RAG orchestration class
[^routes]: RAG routes
