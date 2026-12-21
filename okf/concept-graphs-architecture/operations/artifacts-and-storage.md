---
type: Operational Reference
title: Artifacts and storage
description: How process-scoped runtime objects and serialized pipeline artifacts are stored and loaded.
tags: [operations, artifacts, storage, pickle, process]
status: stable
generated: { by: pi-agent/gpt-5.5, at: 2026-09-01T00:00:00Z }
sources:
  - id: readme
    resource: /README.md
    title: README processes and storage
  - id: loader
    resource: /src/pipeline/load_utils.py
    title: FactoryLoader
  - id: base
    resource: /src/pipeline/base.py
    title: BaseUtil persistence helpers
  - id: context
    resource: /src/api/context.py
    title: AppContext storage state
---

# Process storage layout

The default file storage root is `tmp/`. Each corpus/process gets a directory:

```text
tmp/<process>/
```

Typical serialized artifacts are named with the process and step:

```text
tmp/<process>/<process>_data.pickle
tmp/<process>/<process>_data.spacy
tmp/<process>/<process>_embedding.pickle
tmp/<process>/<process>_clustering.pickle
tmp/<process>/<process>_graph.pickle
```

Some code paths save the graph through a path whose suffix is resolved by the pickle helper; operationally it is treated as the process graph artifact.[^readme]

# Active objects

Recently built or loaded artifacts may be held in memory under:

```python
AppContext.pipeline.active_objects[process][step]
```

Route handlers prefer active objects when available and fall back to `FactoryLoader` for persisted artifacts.

# Loader behavior

`FactoryLoader` reconstructs object relationships when loading:

* data loads from a slim pickle (no processed spaCy documents) plus `.spacy` DocBin; `DataProcessingFactory.load()` explicitly hydrates `processed_docs`, whose getter is not a lazy disk loader,
* embeddings reattach data processing objects,
* clusters reattach embeddings,
* graphs load as a list of NetworkX graphs.[^loader]

# Empty RAG documents despite saved data

Pre-fix preprocessing persistence cleared the returned object's `_processed_docs` list after writing the DocBin. `BaseUtil` then cached that emptied object. Phrase chunk sets remained present, so embedding/clustering/graph steps could still succeed, while RAG's cache-first DATA lookup produced no chunks. The fix preserves the live list while keeping the on-disk pickle slim; no artifact-format migration is required. A nonzero file size alone cannot prove the remote sidecar contains usable documents.

For an already affected live cache, an operator-approved process restart can clear the cache and let RAG reload the existing trusted pickle/DocBin pair through the supported loader; do not rerun preprocessing merely to clear the cache on an unfixed release. This is a recovery option, not an instruction to restart automatically: it interrupts in-flight jobs and needs the configured spaCy model available. If cold loading still reports zero documents, obtain counts for the selected process/cache/view and sidecar from a trusted operator before changing anything. Do not delete artifacts/indexes, force initialization, or unpickle unknown user artifacts for diagnosis. The local fix is not included in an already published `1.3.0` image.

# RAG completion record

`tmp/<process>/rag-index-state.json` records schema **v2**, explicit `exact-provenance-passages-v2` format, incomplete/failed/complete state, a fingerprint, and expected chunk document count. All old v1 markers are refused, including with unchanged selected settings. The fingerprint additionally binds the validated persisted process input binding and exact-provenance grouping/serialization format. Only validated retained references and compatible selected/actual structured settings can complete a bound process. Server references must match the datasource, but concrete-index equality with an input alias is not required and alias membership is not frozen. Atomic same-directory replacement fsyncs both file and directory; temporary files are cleaned on failure. The fingerprint binds store endpoint/index, selected/actual settings, splitter config, and DATA pickle/DocBin size plus mtime_ns. Only hashes/count/state are stored, not URLs, credentials, chatter/API config, IDs, documents or vectors. The DATA pair must exist; it is only statted for identity, not read/unpickled by the marker helper.

Missing/corrupt/mismatched evidence never adopts a nonempty index as ready. Legacy completed indexes without evidence are **unverified** and require an operator's explicit rebuild decision; there is no automatic migration or count-only adoption. A caller-requested force invalidates readiness/evidence before a single worker reset. Failed markers remain noncomplete even if Marqo writes a partial batch after a client exception. Do not remove the marker or force/rebuild indexes as a diagnostic workaround; deployments must independently receive the code update.

## Exact-provenance deployment boundary

Old/mixed RAG chunk indices cannot be adopted or repaired by question-time lookups. A new-format RAG-only rebuild requires **explicit operator approval and a force request**; no reset/reindex/deployment is performed by this source change. Complete trusted retained DATA/spaCy references permit reuse of existing preprocessing and embedding/cluster/graph artifacts unchanged. Missing/conflicting server provenance refuses initialization rather than guessing from bare IDs/names. Genuinely unbound corpus data uses process-local doc_index groups and non-openable citations. Marker/status/question checks stat the artifact pair; they do not deserialize or scan it. Existing file-stat/same-count external-mutation and single-API-process coordination limitations remain.

# Vector-store artifacts

When embeddings are stored in Marqo instead of a local pickle, the embedding pickle may contain a small config dictionary (`client_url`, `index_name`, `model_name`, `dtype`) rather than the embedding matrix itself. Loading then reconnects to Marqo and retrieves embeddings.

# Document-addition provenance

Added documents are represented in graph node `documents` attributes and in Marqo/vector-store metadata. Deleting a document removes provenance from both sides when vector-store configuration is available.

[^readme]: README processes and storage
[^loader]: FactoryLoader
