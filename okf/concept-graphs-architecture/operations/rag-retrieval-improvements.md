---
type: Operational Reference
title: RAG retrieval quality improvement plan
description: Proposed investigation and improvements for questions that appear to require matching keywords.
tags: [operations, roadmap, rag, retrieval, evaluation, graph-guidance]
status: draft
sources:
  - id: vectorstore-service
    resource: /src/api/services/rag_vectorstore.py
    title: RAG index settings and splitter configuration
  - id: splitter
    resource: /src/rag/text_splitters.py
    title: Preprocessed document splitting
  - id: retrieval
    resource: /src/rag/embedding_stores/marqo.py
    title: Hybrid passage retrieval
  - id: context
    resource: /src/rag/marqo_rag_utils.py
    title: Passage excerpt selection and token budgets
  - id: question-route
    resource: /src/api/routes/rag.py
    title: Restricted retrieval and answer preparation
  - id: graph-creation
    resource: /src/core/graph/creation.py
    title: Phrase graph nodes and similarity edges
  - id: graph-response
    resource: /src/api/services/artifact_responses.py
    title: Graph response data and adjacency weights
---

# RAG retrieval quality improvement plan

**Status: broader improvements remain proposals; only splitter-option forwarding is fixed (unreleased).** The user reports that questions need keywords reasonably matching an indexed phrase. This is a quality symptom, not evidence that retrieval explicitly requires lexical overlap. This note authorizes no code, deployment, provider calls or index rebuilds.

## Current behavior and evidence

* RAG indexes reconstructed source-document text from processed spaCy Docs, grouped by exact source identity. It is not limited to extracted noun phrases; phrase/graph extraction is a separate representation. Included documents can still be restricted by a DATA topic view and the question's exact document allowlist.
* Source defaults select `hf/multilingual-e5-base` with normalized embeddings. Marqo additionally creates three-sentence embedding windows with one-sentence overlap. These defaults do not establish the settings of an existing deployed index.
* Retrieval uses one HYBRID search, `alpha=0.6`, and at most 15 returned passages. CG imposes no lexical-match requirement. Candidate depths and retrieval/ranking methods are left to Marqo defaults; verify deployed behavior before attributing the symptom to lexical gating.
* Each retrieved passage contributes at most 150 local-tokenizer tokens. An exact highlight selects a surrounding window; a missing/unmatched highlight selects a bounded prefix. The recent bounded-fallback fix prevents oversized context, but cannot ensure that the prefix contains the answer.
* **Splitter-option forwarding fixed:** the fill service now passes inherited constructor options through for validation, preserving metadata-option handling. Previously `getfullargspec(PreprocessedSpacyTextSplitter).args` excluded `chunk_size` and `chunk_overlap` accepted through `**kwargs`; new fills now honor the fallback `400/100` when no splitter configuration is supplied. Existing indices are not rewritten. The inspected local LangChain base defaults are `4000/200` characters, not tokens. Deployed dependency defaults have not been independently verified. Individual oversized input lines also are not subdivided by the current merge-only splitter.
* No question rewriting or reranking is currently applied. The answer prompt requests source-supported answers and abstention for unrelated context.

Relevant source: [fill service](../../../src/api/services/rag_vectorstore.py), [splitter](../../../src/rag/text_splitters.py), [retrieval](../../../src/rag/embedding_stores/marqo.py), [excerpt selection](../../../src/rag/marqo_rag_utils.py), [question route](../../../src/api/routes/rag.py).

## 1. Establish a small quality baseline

Use a small, approved set of questions with known supporting documents/passages. Include direct terminology, paraphrases, synonyms, abbreviations, German formulations, and questions unsupported by the allowed corpus. Keep each question's document scope fixed across experiments.

For each case, distinguish:

1. Was the supporting material present in the indexed, allowed corpus?
2. Did retrieval return its chunk, and at what rank?
3. Did the final excerpt actually retain the supporting sentences?
4. Did the answer use that evidence correctly, with the right citation or appropriate abstention?

Track retrieval recall at the selected depth, evidence retained after excerpting, answer/citation correctness, latency and provider/context cost. Use controlled evaluation fixtures; do not add routine logging of private questions, passages or identifiers. Change one factor at a time.

## 2. Improve context selection first

**Hypothesis to test:** semantic retrieval finds a relevant chunk, but an unmatched highlight causes the 150-token prefix to omit the useful paragraph. This is especially plausible for coarse chunks; it is not yet a measured explanation of the reported questions.

Proposed changes:

* Investigate whitespace differences between Marqo highlights and stored text. If normalization is used for locating evidence, map matches back to the original chunk and return original-text slices; do not invent matches or document offsets.
* Prefer relevant sentences plus neighboring context over unconditional prefixes.
* Evaluate relevance-aware context allocation: fewer well-supported excerpts with more surrounding context may outperform 15 equally short excerpts.
* Keep both per-passage bounds and an explicit whole-prompt budget appropriate to the provider tokenizer. The current local-tokenizer limit alone is not a provider-context guarantee.

These are query-time/context changes and do not inherently require reindexing.

## 3. Correct and evaluate chunking

* **Implemented:** forward inherited splitter options and let the constructor validate them rather than silently dropping them.
* **Covered by a small parametrized regression:** fallback and explicit character size/overlap reach an inherited `**kwargs` constructor; metadata options remain separate. Do not assume `400/100` is the optimal configuration merely because it was intended as a fallback.
* Compare sentence-aware or token-aware chunking, including oversized individual lines. Choose sizes using the baseline, preserving useful surrounding context and exact source identity.
* Rebuild only the affected RAG index when chunk boundaries or overlap change. Existing trusted DATA can be reused; preprocessing and concept-graph regeneration are not inherently required.
* The forwarding-only fix deliberately leaves existing completion evidence valid and does not migrate stored chunks. Existing indices retain their old effective boundaries until a separately approved manual RAG-only rebuild; do not assume that activation alone applies the corrected sizes. Revisit compatibility explicitly for any future chunking-format changes.

Any rebuild needs separate operator approval; do not automatically reset a healthy index.

## 4. Tune retrieval, then consider query rewriting

* Verify the deployed index model, query-prefix handling and Marqo retrieval/ranking defaults. Cached public Marqo source resolves query prefixes through model defaults; missing E5 prefixes are not established. Do not blindly add prefixes twice.
* Compare semantic-only retrieval with current hybrid retrieval and a small set of hybrid weights on the same evaluation cases.
* If recall is adequate but ranking is weak, evaluate bounded candidate retrieval followed by question-specific reranking, retaining a smaller context set. Increasing the current 15-result bound would be an explicit implementation/contract decision, not an already available request option.
* Only then consider a faithful retrieval-query rewrite with domain synonyms and expanded abbreviations. Keep the original question for answering; rewritten terms are search hints, not source evidence. Measure any extra LLM latency/cost.

Weighting, query-only rewriting, context selection and reranking need no vector rebuild by themselves. Changing the embedding model, passage embedding prefix or stored chunk text requires a RAG rebuild. Query-prefix-only adjustments do not themselves alter stored vectors, but must be compatible with the model's passage encoding.

## 5. Evaluate concept-graph steering within the document scope

**Feasibility: supported by existing graph data, but not implemented in the RAG request path.** Start with graph-guided conventional RAG, not a full GraphRAG architecture.

### Available signals and current gaps

* CG graph nodes represent extracted/possibly merged phrases with labels and document provenance. Edges combine phrase-string and embedding similarity; weights and optional significance are exposed by graph responses. They express association, **not typed factual relationships or evidence of causality**. See [graph creation](../../../src/core/graph/creation.py) and [graph responses](../../../src/api/services/artifact_responses.py).
* TOP already derives the document subselection from selected concepts and their associated phrases/documents. However, the RAG question carries only scope and exact document references: the graph selection itself does not reach CG's RAG preparation. The current strict request contract does not accept a graph-steering field.
* Published TOP concepts may exclude phrases. Re-fetching an entire original CG graph would not necessarily reproduce the effective user selection. TOP's inspected Neo4j import retains neighbor relationships but not their numeric weights; do not assume weighted guidance is available there.
* Graph numbers and phrase-node IDs are process/snapshot-local. Current graph responses have no generation token, and RAG completion does not bind the graph artifact. Some existing document-concept helpers use bare document IDs; they cannot establish exact source membership for this feature.

### Small proposed approach

1. Keep the frozen exact document allowlist as the hard retrieval boundary. The graph provides **soft steering**, never permission to add documents.
2. Define a bounded selection descriptor and explicitly carry it through the API layers. Resolve the matching process, effective concept/phrase selection and exclusions, and compatible graph generation. Do not equate published TOP concept IDs with CG phrase-node IDs or trust arbitrary client labels as authoritative graph facts. This requires deliberate contract/forwarding work, not an unvalidated extra JSON field.
3. Begin with selected concept labels and a small, relevant weighted neighborhood as query hints or candidate-reranking signals. Keep the original question primary and use it for answering; cap graph influence to avoid steering every question toward generic/high-degree concepts.
4. Prefer terms with support in the allowed documents where exact provenance can establish that support. Do not join sources by bare ID, invent passage-to-node alignment, or assume phrase offsets locate text in reconstructed RAG chunks.
5. Use graph hints only to choose or order document evidence. Graph labels, paths and summaries must not become factual evidence or document citations themselves. If compatible guidance cannot be resolved, omit the optional hints and retain ordinary retrieval within the same exact scope.

Evaluate against hint-free retrieval on identical questions and document scopes. Measure paraphrase recall, retained supporting evidence, answer/citation correctness, drift toward unrelated graph neighbors, and latency/context cost. Include cases where the selected concept neighborhood is less specific than the question.

Query-time hints, reranking and context selection do **not inherently require reindexing**. Persisting graph membership in chunk metadata or materially changing the chunk representation could require a RAG rebuild. Typed relation extraction, community summaries and graph-evidence answering would be separate architecture proposals.

## Non-negotiable invariants

* Preserve exact datasource/concrete-index/document identity and passage-to-citation association.
* Apply the same exact document restrictions to every retrieval candidate; never broaden to the corpus as a fallback.
* Retain pre-prompt provenance checks and fail-closed behavior.
* Do not naively partition restricted HYBRID searches and merge incomparable scores. Any multi-query/reranking design needs an explicit, evaluated ranking strategy.
* Preserve truthful abstention when the allowed evidence cannot support an answer.

## Suggested implementation order

Splitter forwarding is fixed. Remaining proposed order: baseline → evidence-aware excerpt selection → evaluate corrected chunking with an approved manual RAG-only rebuild → retrieval/reranking tuning → optional query rewriting. Graph-guided steering is an additional bounded experiment after the baseline and context-selection work, not a prerequisite for the core fixes. The ordering is a starting hypothesis; baseline results should determine which step has the highest value.
