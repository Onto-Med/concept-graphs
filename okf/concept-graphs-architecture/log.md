# Bundle Update Log

## Release 1.3.0 deployment references
* **Versioning/operations**: Synchronized project, lockfile root, OpenAPI and active registry-image Compose references to `1.3.0`. Canonical stack now uses the user-reported published GHCR API release with `pull_policy: missing`, without a build prerequisite. Updated current version/startup guidance; publication and release entrypoint were not independently verified. Other service versions/settings and historical migration references are unchanged; no runtime actions.

## Canonical NLP stack Compose
* **Operations**: Added `docker-compose.stack.yml` as the single source of truth for the NLP deployment, with default project `top-nlp`, project-scoped empty storage/`nlp` network, published `ghcr.io/onto-med/concept-graphs/concept-graphs-api:1.3.0` (superseding the initial checkout build), registry-verified equivalent Elasticsearch `8.9.1` and Marqo `2.24.4-cloud` version tags, explicit Neo4j password bootstrap and configurable loopback ports/ES heap. Neutral environment names are `STACK_BIND_ADDRESS`, `API_PORT`, `ELASTICSEARCH_PORT`, `MARQO_PORT`, `NEO4J_HTTP_PORT`, `NEO4J_BOLT_PORT` and `ELASTICSEARCH_HEAP`. See `operations/stack-compose.md` and `docs/stack-compose.md` for model/dependency costs, endpoint configuration and configuration-only validation; renaming changes no runtime policy or data. Neo4j now uses `5.11.0-community` with explicit user approval for the new empty stack: same application version, different index, Linux/amd64 manifest, configuration and layers from the historical image; not byte-equivalent. Neo4j/Elasticsearch/Marqo version-tag verification used anonymous public registry metadata only; API 1.3.0 publication is user-reported, not independently verified. No image layers were downloaded. No data migration or runtime actions; the historical host-specific migration reference remains unchanged.

## Full-stack Compose snapshot
* **Operations**: Added a host-specific `top-nlp` snapshot for the observed API/Neo4j/Elasticsearch/Marqo containers, with existing external volumes/network and pinned local images. Added migration/validation boundaries; no container adoption, runtime changes or application/module changes. PostgreSQL/backend/frontend remain excluded.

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
