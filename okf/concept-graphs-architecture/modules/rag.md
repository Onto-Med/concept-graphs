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

The Marqo chunk adapter validates every `add_documents` result, including dict responses and nested client/server batch lists. Every requested chunk needs an explicit successful item status; missing, inconsistent, partial-failure, or batch-error responses fail closed. It retains SDK batching at 64 and its existing request arguments/return contract. Failures expose only aggregate counts, numeric HTTP statuses, and allowlisted public error codes (no messages, document IDs/text, vectors, or credentials). The fill service catches submission/verification exceptions, marks `ready=false`, `initializing=false`, and records a safe error rather than logging successful submission or leaving readiness stuck. Other stores' existing successful `add_chunks` return behavior remains supported.

A successful bulk response and a nonempty index are separate checks. An empty immediate stats result is not proof of rejected documents. Cached Marqo SDK 3.18.0 sends client batches with `refresh=false`; its inspected batch method contains no final refresh call despite a comment suggesting one. No refresh, retry, model/config change, or reindex workaround is added. A failed initialization thread returning `False` remains blocked by the existing `/rag/init` thread guard in the same API process (even with force); clearing that in-memory state requires an operator-approved process restart or a separate route-lifecycle fix. Calling init for an empty store starts filling and resets its index even without `force`, so it is not a read-only diagnostic.

`GET/POST /rag/question` requires a ready active RAG component. It retrieves chunks for the question, optionally filters by document ids, extracts highlighted source text, invokes the RAG chain, and returns an answer plus source metadata JSON.[^routes]

# Prompt profiles

`src/rag/prompts.py` resolves prompt profiles from `conf/rag/localization/<profile>.yml`, falling back to built-in English/German prompts. The request `prompt_template` can select a `profile`, provide a direct `template`, or use the older inline `templates`/`input_variables` shape. See [Prompt profiles](/operations/prompt-profiles.md).

# Extension points

* `src/rag/chatters/base.py` defines the chatter abstraction.
* `src/rag/chatters/blablador.py` and `ollama.py` provide concrete chatters; `BlabladorChatter` forwards provider-specific `extra_body` options to `ChatOpenAI`.
* `src/rag/embedding_stores/base.py` and `marqo.py` define chunk vector-store behavior.
* `src/rag/text_splitters.py` converts preprocessed spaCy documents into chunks.

[^rag]: RAG orchestration class
[^routes]: RAG routes
