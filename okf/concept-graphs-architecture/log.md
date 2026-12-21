# Bundle Update Log

## RAG durable completion / explicit retry (unreleased)
* **Review correction**: Preserve existing completion evidence on non-mutating non-force refusals/provider failures; only an attempt that invalidated evidence for force/indexing may replace it with failed state. Added config-A → refused-B → reusable-A and chatter/prompt-failure → corrected-reuse regressions, retaining inactive requested-component behavior.
* **RAG/API**: Replace result-truthiness thread guarding with actual liveness and local locked registration-before-start. Persist atomic incomplete/failed/complete evidence bound to endpoint/index/settings, DATA artifact stats and splitter config. Completion requires confirmed bulk items and exact expected chunk document count; nonempty unverified/legacy indexes return HTTP 409 without reset/upsert. Empty failed attempts can be explicitly retried. Force invalidates old readiness/evidence before a single worker reset using selected settings; it is never performed automatically.
* **Validation/limits**: Added generated offline tests for cold reuse, partial/late writes, source/store/config mismatch, liveness, force/reset/start/persistence failures and marker privacy/atomicity. Documents and vectors are distinct counts. This supersedes the older failed-thread/nonempty-adoption limitations below; file-stat identities and local locking do not detect external same-count mutation or provide distributed worker coordination. No deployment/runtime actions were performed.

## RAG safe exception diagnostics / SDK timeout investigation (unreleased)
* **API/RAG**: Generic indexing failures now identify submission versus verification, a sanitized exception class, optional numeric status and allowlisted SDK error code. Raw exception/body/request details remain suppressed; readiness/error schema and bulk validation are unchanged.
* **Source/validation**: Cached SDK 3.18.0 defaults `Config.timeout` to `None`, forwarded unchanged to Requests; `Client` and current RAG config expose no timeout knob. No timeout/retry/index change was made. Offline tests cover raw ReadTimeout, SDK timeout/status errors, untrusted metadata, exact bulk-call arguments and failed-but-nonempty status. Documented that 64 stored documents versus 91 planned chunks and a lone completed POST do not establish which client stage failed; vector count is not chunk count. Existing nonempty-index init behavior cannot prove completeness.

## RAG bulk-response validation (unreleased)
* **RAG/API**: Validate Marqo dict/nested batch responses and all item statuses before successful submission logging. Rejections or missing/ambiguous results report safe counts/statuses/allowlisted codes, not document content or raw errors. Submission/verification exceptions now clear initializing/readiness and preserve a safe status error. Request batching and API schemas remain unchanged; no retries, refreshes or index/model configuration changes added.
* **Validation/limits**: Generated mocked fixtures cover 64+27 batches, nested/server forms, mixed failures, ambiguous results, safe error handling and status lifecycle. Remote count-zero logs do not establish rejection versus visibility delay; SDK 3.18.0 uses `refresh=false` for client batches. Existing failed-thread retry guard remains a separately documented limitation.

## RAG initialization GUI response rendering (unreleased)
* **GUI**: Render decoded API string acknowledgements and error payloads as text instead of asking Streamlit to parse them as JSON source. Structured displays, API response shape, and HTTP-client decoding remain unchanged.
* **Contract/validation**: Documented initialization versus readiness and restart registration semantics in the GUI/API modules. Local Flask responses passed through mocked requests/Streamlit cover async startup, existing filled store, pending thread, structured payloads, and string errors without indexing or remote access.

## DATA persistence / empty RAG cache fix (unreleased)
* **Core/storage/RAG**: Preserve the live processed-document list when serializing the slim DATA pickle alongside its DocBin. Previously saving cleared the object later preferred by cache-first RAG loading, although phrase chunk sets and disk DocBin survived. Documented explicit hydration versus non-lazy access, safe operator-approved cold-cache recovery, and published-image caveats.
* **Validation**: Added a generated blank-spaCy fixture covering slim pickle, hydrated cold load, retained warm-cache documents, provenance and RAG text/metadata/offsets. Focused persistence/provenance/splitter tests pass; no existing user artifacts or remote services were accessed.

## Release 1.3.0 deployment references
* **Versioning/operations**: Synchronized project, lockfile root, OpenAPI and active registry-image Compose references to `1.3.0`. Updated current version/startup guidance; publication and release entrypoint were not independently verified. Other service versions/settings are unchanged; no runtime actions.

## 2026-09-03
* **Update**: Added backend-neutral query-expansion relation vocabulary and response model fields for optional semantic `concepts`/`relations`; clarified that search-engine-specific query construction is outside `src.query_expansion`.
* **Cleanup**: Refreshed query-expansion OKF notes after the hybrid mini-ontology implementation: clarified no default grounding source is used, documented `{relations_json}` prompt injection, updated future-work status, and marked the old query-mode note as superseded downstream-translation context.
* **Historical update**: Briefly centralized query-expansion category options via `ALL_EXPANSION_CATEGORIES`; this was superseded by runtime domain-profile category vocabularies while keeping `categories.py` as fallback helper data.
* **Historical update**: Promoted query-expansion profile YAML into runtime domain profiles with category/default metadata; this was later refined by the ontology/profile split where ontology files own stable IDs/defaults and profiles own localized descriptions.
* **Rename**: Moved built-in query-expansion domain profiles from `conf/query-expansion/localization/` to `conf/query-expansion/profiles/`; no legacy localization-path fallback is kept.
* **API/GUI**: Added query-expansion domain profile metadata endpoints and changed the Streamlit GUI to use an API-backed domain-profile select box instead of reading local profile files directly.
* **Update**: Standardized query-expansion domain profile IDs and filenames to canonical underscore names such as `medical_de`; profile inputs with spaces or hyphens normalize to underscores, and bare language codes no longer imply medical profiles.
* **API**: Extended query-expansion profile metadata with applicable backend-neutral semantic relations (`id`, `label`, `description`, source/target category constraints) so downstream clients can intersect supported relation IDs without duplicating Concept Graphs relation definitions or exposing retrieval strategies.
* **API**: Added `default_relations` to query-expansion profile metadata and built-in medical profiles as semantic defaults for client-side relation mapping pre-population; these defaults are filtered to available profile relations and do not imply retrieval/query behavior.
* **API**: Added UI-only category/relation display labels to query-expansion profile metadata; labels may come from profile `category_labels` / `relation_labels` and fall back to title-cased IDs, while IDs remain the stable payload values.
* **Historical update**: Briefly moved built-in query-expansion semantic relation definitions into `medical_en` / `medical_de` profile YAML via `relation_definitions`; this was superseded by the ontology/profile split below.
* **Refactor**: Split query-expansion prompt profiles from semantic ontologies: built-in profiles now reference `conf/query-expansion/ontologies/medical.yml`, ontologies own stable category/relation IDs and defaults, profiles own prompt text plus localized labels/descriptions, and `relations.py` remains fallback/helper data.
* **Docs**: Added README guidance for adding query-expansion ontologies/profiles, including YAML examples and profile field meanings.

## 2026-09-02
* **Historical design note**: Added `operations/query-expansion-query-modes.md`; this note is now superseded and retained only as downstream query-translation context.

## 2026-09-01
* **Update**: Added `main.py` development-server CLI parsing for `-p/--port`, `--host`, `--storage-dir`, and `--debug`; default bind is now documented as `127.0.0.1:9010`.
* **Creation**: Added optional `src.gui` Streamlit frontend notes, documenting its thin-client API role and four tabs for pipeline, graph inspection, RAG, and query expansion.
* **Update**: Added future-work notes for query expansion: keep categories as default, evaluate category-free prompts as an experiment, test category-plus-mini-ontology profiles, and consider runtime-configurable domain category profiles for non-medical SONs.
* **Update**: Refreshed bundle after branch merge: documented `POST /query-expansion`, file-based RAG/query-expansion prompt profiles, version synchronization script, version `1.1.2`, and expanded test coverage (`66 passed` in `STATUS.md`).
* **Creation**: Created the Concept Graphs Architecture OKF bundle with system, runtime, workflow, interface, module, and operations concepts.
