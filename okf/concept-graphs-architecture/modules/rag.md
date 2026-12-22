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

The Marqo chunk adapter validates every `add_documents` result, including dict responses and nested client/server batch lists. Every requested chunk needs an explicit successful item status; missing, inconsistent, partial-failure, or batch-error responses fail closed. It retains SDK batching at 64 and its existing request arguments/return contract. Failures expose only aggregate counts, numeric HTTP statuses, and allowlisted public error codes (no messages, document IDs/text, vectors, or credentials). The fill service catches submission/verification exceptions, marks `ready=false`, `initializing=false`, and records a safe error rather than logging successful submission or leaving readiness stuck. Generic diagnostics identify the submission/verification stage, sanitized exception class, optional numeric status/allowlisted SDK error code, plus bounded `cause_classes` and `errno` when available, never raw exception text. The shared formatter traverses at most seven actual exception objects (outer plus up to six cause types), following cause/context, an instance-dictionary exception-valued reason, and exception-valued args only. It examines the first four argument entries per object and follows at most four argument links overall; cycles and duplicate names are suppressed in stable traversal order. Names follow the existing ASCII-identifier/80-character policy. Only the first valid built-in integer errno (1–65535, outer first) is emitted; strings, booleans, int subclasses and raw messages/args/response details are omitted. Built-in descriptors avoid evaluating custom exception properties. A stored partial batch can therefore coexist with `active=false`; vector counts can exceed document counts due to server-side text splitting and do not establish ingestion completion. Other chunk-store implementations must explicitly opt in to confirmed per-item acceptance and implement document-count and stable completion-identity methods; unsupported stores fail closed rather than manufacturing completion evidence.

A successful bulk response and complete stored data are separate checks: completion now requires every chunk confirmed and `document_count == expected_count > 0`, not merely a nonempty index or a vector count. `src/rag/index_state.py` atomically persists incomplete/failed/complete evidence under the process directory. Identity binds endpoint/index, selected and actual settings, splitter config, and DATA pickle/DocBin size/mtime_ns without deserializing artifacts or persisting their content or credentials. Source/settings changes during filling refuse completion.

Cached Marqo SDK 3.18.0 sends client batches with `refresh=false`; its inspected batch method contains no final refresh call despite a comment suggesting one. A visibility delay fails safely on count mismatch; no polling/automatic retry or timeout change is added. Thread guards use actual liveness. An empty failed attempt can be explicitly retried normally without resetting the index. A nonempty partial or legacy index lacking matching completion evidence is refused with HTTP 409, including after API restart. Only an explicit caller-requested force rebuild invalidates old readiness/evidence and resets once; this code change does not authorize an operator to execute such a destructive request.

`GET /rag/question` questions the corpus; POST requires strict `{scope: corpus|documents, documentReferences?: [...]}`. Corpus forbids the reference property, even null/empty; documents requires a non-null array. Legacy ID fields, request limit, unknown fields, GET bodies and restriction query arguments are rejected. Limits are local: 4 MiB body, 10000 submitted references, 1 MiB generated filter and 15 retrieved passages. Exact tuples are deduplicated without rewriting identities. Empty allowlists and no usable passages return localized `no_sources`, citations `[]`, without LLM invocation. Question errors are non-2xx `{code,message}`; provider/status diagnostics omit raw exception content.[^routes]

`provenance.py` validates retained server `reference` and spaCy `upload_reference` strictly, never inferring identity from display `doc_id`. Tagged canonical tuples produce opaque SHA-256 source keys using the standard library. An optional splitter grouping hook preserves existing text/separator/stripping semantics while separating exact sources; genuinely unbound input uses retained `doc_index`. Malformed/conflicting provenance is refused, not relabelled unavailable. Server input requires every retained reference to match the persisted datasource; configured aliases are not compared to concrete indices. Upload identities use a separate namespace and matching persisted upload binding. Factory preprocessing and embedding/cluster/graph formats are unchanged.

Chunks store flat source kind/key, datasource/concrete-index/ES-ID or upload-ID/document-ID plus existing chunk/name/text fields. Both selected and actual structured field types, sourcekey filter feature and text tensor settings are checked. Completion schema **v2**, explicit `exact-provenance-passages-v2` format and process binding join the fingerprint; all v1 markers are refused. Only complete validated ingestion with confirmed items, stable identity and exact positive chunk count can complete. Old/mixed indices require an **operator-approved explicit RAG-only force rebuild**; no automatic adoption/migration/reset. Complete trusted DATA/DocBin can be reused without rebuilding other pipeline artifacts.

Restricted retrieval performs **one bounded ranked SDK search**, with balanced binary OR groups of `sourcekey:<hex>` equality leaves (at most 14 OR levels for 10000 unique keys), not a flat OR chain. Only locally derived 64-character hexadecimal keys enter the expression. Every raw and extracted passage/key/reference is validated before LLM context; any unexpected/missing/conflicting restricted provenance fails the entire request with 409, never selective omission or unrestricted fallback. Compatible unindexed allowlist members contribute nothing; no original ES lookups or per-question artifact scans occur. Requests revalidate completion/settings/count/binding before retrieval and again before prompting. `documents_from(..., concat_by=None)` preserves each passage and `[0]`, `[1]` prompt association. Answers have required `answer`, `scope`, `retrievalOutcome`, and typed `citations`; no JSON-string `info`. Citation IDs are response-local; optional literal answer markers indicate prompt association only. Names/snippets are plain text. Unbound corpus citations remain non-openable, repeated same-document passages remain distinct, and original-document offsets/freshness are not claimed.

Marqo search responses may omit empty inactive provenance strings. `passage_source()` restores only absent known-inactive placeholders in a local copy: server upload fields, upload server fields, or unbound datasource/index/upload placeholders (never its active document-index string or source kind/key). Explicit null/wrong-type/nonempty conflicting values still fail, as do missing/blank active identity fields, forged source keys and binding/allowlist mismatches. Caller metadata is not mutated; the same validation applies before/after extraction and prompt-document construction. This read-compatibility correction changes no stored metadata or completion format and requires **no index rebuild**.

`supportsExactDocumentScope` attests only local ready format/settings/provenance enforcement plus a valid server process binding. Unknown, unready, unbound and upload processes report false. **It is not permissions proof**: current user authorization/configured source access and end-to-end forwarding capability must be enforced/aggregated by TOP/backend/trusted integration; an alias binding does not freeze membership.

### Filter evidence and interoperability boundary

Read-only official documentation: https://docs.marqo.ai/other-resources/guides/filter-dsl/ documents fielded equality, uppercase OR and parenthesized grouping (also newer IN syntax, deliberately not needed here). Hex keys require no quoting/escaping; raw identities never enter DSL. The current public page is not version-pinned to deployed `2.24.4-cloud`; attempted versioned documentation paths were unavailable. It specifies no numeric expression-length or clause-cardinality maximum. Local limits above are **not claims about server limits**. Cached SDK 3.18.0 `marqo/index.py:216–314` documents `filter_string` as a search prefilter and `limit` as maximum documents, forwarding the filter once. Syntax/search-call and fail-closed behavior are source/mock-tested, **not live Marqo/ES/LLM interoperability-tested**. A server rejection remains a safe non-2xx error, never a fallback. Deployment must verify version-specific filter limits/interop before advertising end-to-end support.

The balanced query-builder correction avoids the linear-depth YQL generated from a flat OR list, which can overflow Vespa's parser. Public Marqo **2.24.4** preserves parenthetical subtrees in its [DSL parser](https://github.com/marqo-ai/marqo/blob/14f09a4ad1d7976e646520c7098c095f40751f9d/src/marqo/core/search/search_filter.py#L559-L651) and [structured YQL serializer](https://github.com/marqo-ai/marqo/blob/14f09a4ad1d7976e646520c7098c095f40751f9d/src/marqo/core/structured_vespa_index/structured_vespa_index.py#L774-L835). This is static source evidence, not proof of cloud-image correspondence or live 10000-key interoperability. Local structural/mock tests check every leaf, binary grouping/depth, bounds and single-search/no-fallback behavior. Scope, ranking parameters, metadata and completion format are unchanged: **this query-only fix needs no index rebuild or new initialization**; existing matching verified v2 indices remain reusable.

# SDK timeout and partial-ingestion limits

Cached Marqo SDK 3.18.0 `Client` has no `timeout` constructor argument. It creates `Config(timeout=None)` and passes this unchanged to Requests; the current chunk-store code only supplies `Client(url=...)`. Thus this source has no configured SDK connect/read deadline. `Config.timeout` is annotated `Optional[int]` but forwarded without conversion; Requests accepts seconds as a number or `(connect_seconds, read_seconds)`, not milliseconds or `timedelta`. A future explicit configuration would need an approved application change to set the client's config; neither `Client(timeout=...)` nor a RAG `vectorstore_server.timeout` knob currently exists. No timeout change is made based on partial-index evidence alone.

The SDK submits client batches sequentially. An exception while awaiting, decoding or processing the first response prevents later batches from being sent; server-side work may still complete after a client disconnect. A single completed document POST and a 64-document index do not prove that the second batch failed or that a timeout occurred. Safe exception metadata is needed. Nonempty indexes no longer bypass durable completion checks after failed-thread state is lost. Remaining limits: fingerprints use file stats rather than content hashes, and external same-count document replacement/recreation with identical settings is not detectable. In-memory-only DATA mutations without artifact changes are likewise outside that fingerprint. Local locking assumes one API process coordinates a process/index; it is not a distributed lease.

# Passage snippet budgets

`marqo_rag_utils.py` always applies the per-passage token budget when truncation is requested, including absent or unmatched highlights. An unmatched literal uses a bounded prefix, never the whole over-budget passage; no fuzzy/normalized highlight match or offset is invented. Found highlights select an edge-clamped token window around their character midpoint. Snippets are exact original-text slices, with half-open snippet-relative coordinates; their independent token count is rechecked because byte-level Unicode tokens can share a character span. An indivisible character larger than the budget can yield an empty snippet, which the question route already omits before prompting. Existing provenance validation, citation associations and ranking are unchanged.

Tokenization uses explicit bounded overflow windows (no special tokens), retaining full original offsets so highlights near the end are still reachable. This path calls a tokenizer only, not an encoder: the previous `854 > 512` warning came from Transformers' prospective model-input length check during unrestricted offset tokenization, not proof of an encoder failure. Each new encoding window respects the tokenizer's advertised model limit where finite/positive. The snippet limit is local-tokenizer/per-passage, **not a guarantee about the provider's different tokenizer or total prompt/context budget**. Cached tokenizer selection/loading is unchanged; no model/dependency upgrade is required. The separate `resume_download` deprecation originates in cached Transformers forwarding its default `False` to Hugging Face Hub, which warns for any non-null value; CG supplies no such argument, so it is not suppressed or patched here.

# Prompt profiles

`src/rag/prompts.py` resolves prompt profiles from `conf/rag/localization/<profile>.yml`, falling back to built-in English/German prompts. The request `prompt_template` can select a `profile`, provide a direct `template`, or use the older inline `templates`/`input_variables` shape. See [Prompt profiles](/operations/prompt-profiles.md).

# Retrieval quality roadmap

The [RAG retrieval quality improvement plan](../operations/rag-retrieval-improvements.md) separates current behavior from unmeasured quality hypotheses. Splitter-option forwarding is now fixed: inherited constructor options are passed through and validated, with fallback `chunk_size=400`, `chunk_overlap=100` when no splitter configuration is supplied. Existing verified indices/completion evidence remain unchanged; applying these sizes to existing data requires a separately approved manual RAG-only rebuild. Baseline evaluation, context selection, further chunking evaluation, retrieval/reranking tuning and query rewriting remain proposals, not implemented behavior.

# Extension points

* `src/rag/chatters/base.py` defines the chatter abstraction.
* `src/rag/chatters/blablador.py` and `ollama.py` provide concrete chatters; `BlabladorChatter` forwards provider-specific `extra_body` options to `ChatOpenAI`.
* `src/rag/embedding_stores/base.py` and `marqo.py` define chunk vector-store behavior.
* `src/rag/text_splitters.py` converts preprocessed spaCy documents into chunks.

[^rag]: RAG orchestration class
[^routes]: RAG routes
