---
type: Operational Reference
title: Future work
description: Recommended next steps and design direction for the Concept Graphs project.
tags: [operations, roadmap, future-work, query-expansion, ontology]
status: draft
generated: { by: pi-agent/gpt-5.5, at: 2026-09-01T00:00:00Z }
sources:
  - id: status
    resource: /STATUS.md
    title: Project cleanup status
  - id: query-expansion
    resource: /src/query_expansion/
    title: Query expansion package
  - id: query-expansion-okf
    resource: /okf/concept-graphs-architecture/modules/query-expansion.md
    title: Query expansion module notes
---

# Future work

This page tracks recommended next steps that are larger than immediate cleanup tasks.

# Query expansion direction

The current implementation is a medical MVP with an initial hybrid mini-ontology path: it exposes `POST /query-expansion`, uses LLM-first generation, validates structured output with Pydantic, supports localized prompt profiles, accepts category/relation constraints, can return optional semantic `concepts` and `relations`, and can ground candidates against explicitly configured local YAML/JSON terminology files.

Recommended direction:

1. **Keep categories as the default control mechanism.**
   Stable category IDs make the API response predictable and help prompt control, validation, grouping, and grounding. A completely category-free prompt may be useful as an experiment, but should not replace the default behavior without quality evidence.

2. **Evaluate prompt and structure strategies.**
   Compare category-only prompting, category-plus-mini-ontology prompting, and any general no-category experiment. Track quality, coverage, duplicates, hallucinations, grounding rate, concept grouping quality, and relation validity/usefulness.

3. **Refine mini-ontology behavior.**
   The initial mini-ontology path lets requests select relation IDs and relation definitions connecting categories. Continue refining the default medical relation set and validation behavior. Query expansion should keep returning backend-neutral semantic JSON only; search-engine-specific query construction belongs outside `src.query_expansion`.

4. **Expand ontology/profile support if non-medical SONs matter.**
   Category IDs and backend-neutral relation topology are now runtime-defined by query-expansion ontology files under `conf/query-expansion/ontologies/`, while profiles provide prompt text and localized labels/descriptions. `categories.py` and `relations.py` are kept as built-in medical fallback/helper data for profiles without ontology metadata. Future work should focus on domain-specific grounding/source hints and broader non-medical ontology/profile test fixtures.

5. **Move query-expansion runtime activation toward a RAG-like model.**
   Today, callers provide LLM model/provider/runtime options on each `/query-expansion` request. Long term, query expansion should behave more like RAG activation/status: Concept Graphs should own server-side LLM/runtime activation and default configuration for query expansion, expose active/default status/configuration as needed, and use that active configuration for ordinary expansion requests. Downstream clients such as TOP should normally send only semantic/user choices and data-source-owned profile/relation constraints; per-request LLM model/provider/base URL/API-key injection should be reserved for optional admin/debug overrides rather than required integration behavior. This is an architecture direction only and must not introduce TOP-specific retrieval/query behavior into Concept Graphs.

6. **Improve grounding sources.**
   Local file grounding is implemented. External terminology/ontology adapters, especially HTTP/API-backed sources, remain the most important grounding extension.

# RAG retrieval quality

See the [RAG retrieval quality improvement plan](rag-retrieval-improvements.md) for the reported keyword-dependence symptom, evaluation baseline, context-selection improvements, retrieval/reranking proposals, and feasibility/prerequisites for concept-graph steering within the existing document scope. Only the splitter-option forwarding fix is implemented; the broader improvements remain proposed work. Existing indices are unchanged; applying the corrected sizes to existing data requires an explicitly approved manual RAG-only rebuild.

# Other recommended work

* Continue optional Ruff expansion with bugbear/logging/simplification rules.
* Consider deeper decomposition of larger modules such as `src/core/clustering/word_embedding.py`, `src/core/data/factory.py`, `src/storage/marqo/embedding_store.py`, and `src/pipeline/document_addition.py`.
* Decide whether `/graph/document/add` should also update the external document index server, not only graph/vector-store state.
* Remove obsolete generated caches/artifacts and old commented historical code when safe.
