---
type: Module
title: src.storage package
description: Storage abstraction interfaces and Marqo-backed document/embedding implementations.
tags: [module, storage, marqo, vectorstore]
status: stable
generated: { by: pi-agent/gpt-5.5, at: 2026-09-01T00:00:00Z }
sources:
  - id: interfaces
    resource: /src/storage/interfaces.py
    title: Storage interfaces
  - id: marqo
    resource: /src/storage/marqo/
    title: Marqo storage implementation
  - id: integration
    resource: /src/core/integration_functions.py
    title: ConceptGraphIntegrationFactory
---

# Responsibility

`src.storage` isolates vector/document-store behavior behind abstract interfaces so pipeline, document addition, and RAG code are not hard-wired directly to one storage implementation.

# Interfaces

`src/storage/interfaces.py` defines abstract base classes for:

* `Document`,
* `EmbeddingStore`, and
* `DocumentStore`.

These describe the operations needed for storing embeddings, updating metadata, searching/retrieving entries, and document-level provenance behavior.

# Marqo implementation

`src/storage/marqo/` contains concrete classes:

* `MarqoDocument`,
* `MarqoEmbeddingStore`, and
* `MarqoDocumentStore`.

These classes back phrase embeddings, graph-cluster metadata, and document-addition provenance. Compatibility exports remain in `src/storage/marqo_external_utils.py` and package `__init__` files.

# Integration with concept graphs

`ConceptGraphIntegrationFactory.create()` walks generated NetworkX graphs, collects `graph_cluster` membership per phrase/node id, and updates matching entries in an `EmbeddingStore`.[^integration]

# Exact RAG chunk format (v2)

The separate RAG adapter stores flat exact provenance fields and derived source keys alongside existing chunk/name/text fields; no nested reference blobs are required. Selected/custom **and actual** structured settings must support required field types, sourcekey filtering and text lexical/tensor retrieval. Force preserves selected custom settings. Completion evidence explicitly versions the provenance/grouping format and binding; all v1 markers are incompatible, even with unchanged settings. Nonempty old/mixed indices require an operator-approved explicit RAG rebuild, not adoption/migration/reset from count alone. Existing bulk-item, exact-count, liveness, durable-failure and reset-order guards remain. Phrase/document/embedding/cluster/graph formats are unchanged. See [RAG package](/modules/rag.md) for filter documentation/version limitations and single bounded ranked retrieval.

# Related concepts

* [Pipeline package](/modules/pipeline.md) uses storage during embedding, integration, and document add/delete.
* [RAG package](/modules/rag.md) uses a separate chunk-level embedding-store abstraction. Its Marqo adapter validates bulk/item results before considering chunk submission successful; this does not change `src.storage.marqo` phrase/document operations. See the RAG module for sanitized exception-class/stage diagnostics, the SDK's unset transport-timeout default, and durable completion/retry semantics. Chunk stores now need exact document counts, an endpoint/index/settings identity, and an explicit per-item acceptance guarantee; a nonempty index alone is not reusable evidence.

[^integration]: ConceptGraphIntegrationFactory
