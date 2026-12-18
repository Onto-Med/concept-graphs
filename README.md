[![Code style: Ruff](https://img.shields.io/badge/code%20style-ruff-46a2f1.svg)](https://docs.astral.sh/ruff/)  
Docker Image: 
``
docker pull ghcr.io/onto-med/concept-graphs/concept-graphs-api:<version>
``
# Concept Graphs

Concept Graphs is a Flask API for building, storing, inspecting, extending, and querying concept graphs from document corpora.

A corpus is processed through a pipeline:

1. **Preprocessing**: load documents and extract noun chunks / phrase chunks.
2. **Embedding**: encode extracted phrases into vectors.
3. **Clustering**: group related phrases into concepts.
4. **Graph creation**: build concept graphs from phrase/document relations.
5. **Optional integration**: write graph-cluster metadata to an external vector store.
6. **Optional RAG**: initialize retrieval-augmented generation over processed document chunks.

The API also supports process management, graph inspection, adding documents to existing graphs, deleting added document provenance, asking questions through RAG, and LLM-based query expansion.

The implementation is based on the Concept Graphs approach described in the references.

---

## Requirements

- Python `>=3.11,<3.12`
- [`uv`](https://docs.astral.sh/uv/)
- Optional external services:
  - Marqo/vector store
  - document index server
  - RAG backend/chatter service, depending on configuration

Install dependencies:

```bash
uv sync
```

Run checks:

```bash
uv run --group test ruff format .
uv run --group test ruff check .
uv run --no-sync pytest -q
```

Install GUI extras when you want to use the Streamlit frontend:

```bash
uv sync --group gui
```

---

## Running locally

Start the Flask development server:

```bash
uv run python main.py
```

Default local URL:

```text
http://localhost:9010
```

Swagger UI / OpenAPI UI:

```text
http://localhost:9010/
http://localhost:9010/openapi
```

Start the optional Streamlit GUI in a second shell:

```bash
uv run --group gui streamlit run src/gui/app.py
```

The GUI lets you configure the API base URL from its sidebar.

The OpenAPI document lives at:

```text
api/concept-graphs-api.yml
```

---

## Application factory and runtime state

The app uses a Flask application factory:

```python
from main import create_app

app = create_app()
```

Production servers should call the factory, for example with Waitress:

```bash
waitress-serve --call --port=9007 main:create_app
```

Shared runtime state is attached to the Flask app under:

```python
app.extensions["concept_graphs_context"]
```

That context contains grouped runtime state for:

- running processes and threads
- active pipeline step objects
- file storage configuration
- per-process active RAG state

---

## Docker

### Dockerfiles and Compose variants

The [canonical NLP stack](docs/stack-compose.md) uses `docker-compose.stack.yml` with published API `ghcr.io/onto-med/concept-graphs/concept-graphs-api:1.3.0`, Neo4j, Elasticsearch and Marqo. It requires no checkout build; the historical full-stack snapshot is a migration reference only.

Run the examples from the repository root. Dockerfiles describe image builds; Compose files describe running containers. **Active Compose files have no `build:` section**: they reference the versioned registry image, using the configured tag locally if available or pulling it as needed. The historical migration snapshot is excluded from this guidance. See each file's `image:` setting for its tag. `docker compose build` / `up --build` therefore do not build this checkout.

| File | Purpose and use |
|---|---|
| [`Dockerfile`](Dockerfile) | Installs locked dependencies at build time (`uv sync --frozen --no-group test`). Starts Waitress on container port 9007 with `uv run --no-sync waitress-serve --call --port=9007 main:create_app`; it does not explicitly download NLP models. |
| [`scripts/build-local-image.sh`](scripts/build-local-image.sh) | Builds this checkout with `Dockerfile`, tagging `concept-graphs-api:<project.version>` from `pyproject.toml`; `--lean` selects `Dockerfile-runtime-download` and adds `-lean` to the tag. Accepts an optional image name without a tag (`--help` for usage). Builds only: no push, application start, or Compose changes. Requires Docker and an existing Python 3.11+ with `tomllib`. |
| [`Dockerfile-runtime-download`](Dockerfile-runtime-download) | Defers dependency installation to startup via [`docker-entrypoint-runtime-download.sh`](docker-entrypoint-runtime-download.sh), then optionally downloads NLP/tokenizer models before starting Waitress. For an explicitly chosen runtime-download image, not automatically selected by any Compose file. |
| [`docker-compose.yml`](docker-compose.yml) | Standalone/default registry-image setup on Compose's default network; publishes `9007:9007` and mounts `results` and `durable_uploads`. Despite being the local default, it does not build local source. |
| [`docker-compose-network.yml`](docker-compose-network.yml) | Same registry image, port and storage, joined to the pre-existing external network `concept-graphs-network` for communication with other services. |
| [`docker-compose-network-github-image.yml`](docker-compose-network-github-image.yml) | Same registry image and external network, plus `venv` and `cache` named volumes and `DOWNLOAD_MODELS: "false"`. The filename does not select a different Dockerfile or image tag. |

Both Dockerfiles install the default dependency groups (`vectorstore`, `rag`, `query-expansion`), not the optional `gui` group. Neither starts Streamlit or publishes a GUI port; use the separate GUI instructions under [Running locally](#running-locally).

Build a local image (may download large dependencies even with `--pull=false`):

```bash
bash scripts/build-local-image.sh
# Smaller runtime-download image (same dependencies, installed at startup):
bash scripts/build-local-image.sh --lean
# Optional image name, flags accepted before or after it:
bash scripts/build-local-image.sh my-local/concept-graphs-api --lean
```

Lean uses the existing runtime-download image style (roughly 200 MB before runtime installation; actual size varies). It reduces **image size**, not total system disk usage, and is not CPU-only: dependencies and `uv.lock` are unchanged. The build still installs `uv` and may fetch the base image, but does not install application dependencies or download models. Builds do not mount/create persistent volumes or start containers.

To run the local lean image with the existing GitHub-image variant's persistent `venv`, `cache`, `results`, and `durable_uploads` volumes, use an inline image override (no Compose file changes). From the repository root, with the external `concept-graphs-network` already arranged:

```bash
version="$(python3 -c 'import tomllib; print(tomllib.load(open("pyproject.toml", "rb"))["project"]["version"])')"
docker compose -f docker-compose-network-github-image.yml -f - up -d --pull never <<YAML
services:
  concept-graphs-api:
    image: concept-graphs-api:${version}-lean
YAML
```

Use the same Compose project name as your existing deployment (preserve its `-p`/`COMPOSE_PROJECT_NAME` if set); changing it selects different project-prefixed volumes. Replace the image name above if you built with a custom name. `--pull never` requires the local image to exist. This command starts the service only when you explicitly run it; it keeps the existing network and volume declarations, not a separate set of volumes.

At each startup, the existing entrypoint runs `uv sync --frozen --no-group test` in `/rest_api/.venv`. Initial startup can take substantial network/disk space; the persistent venv/cache avoid repeating all downloads. Lockfile updates are synchronized on subsequent starts, but the persisted venv must remain compatible with the image's Python/platform; do not share it between incompatible runtimes. This Compose variant keeps `DOWNLOAD_MODELS: "false"`; to opt into startup model downloads, add `environment: {DOWNLOAD_MODELS: "true"}` under the service in the inline override. Download caches persist in `/root/.cache`; disabling this startup step does not prevent application model loaders from downloading on demand.

Review the build context before building. [`.dockerignore`](.dockerignore) excludes tests, notebooks, `.venv/`, caches including `.ruff_cache/`, `document_dump.json`, and `uploads/`; it is not a blanket exclusion of all private/configuration files. Do not include secrets in the context.

Start one registry-image variant (choose one, not all three):

```bash
docker compose -f docker-compose.yml up -d
# Only if the external concept-graphs-network already exists:
docker compose -f docker-compose-network.yml up -d
# Alternatively, on that same pre-existing external network:
docker compose -f docker-compose-network-github-image.yml up -d
```

The network variants do not create their external network; arrange it separately before starting them. All three expose the API at `http://localhost:9007` and use the same service name/host port, so they are alternatives rather than parallel stacks.

### Storage and operator settings

All provided Compose files declare named volumes `results:/rest_api/tmp` for process artifacts and `durable_uploads:/rest_api/uploads` for retained ZIP uploads. Compose creates these volumes (normally project-prefixed); they survive container replacement, but removing volumes, for example with `down -v`, destroys their data. Published uploads retain the original archive, manifest and decoded documents separately from process artifacts; they are not removed by process deletion or a later pipeline failure. Failed publication cleans staging rather than publishing a partial upload. Plan retention/backups separately: there is no upload retrieval/deletion API or automatic published-upload cleanup.

The GitHub-image variant additionally mounts `venv:/rest_api/.venv` and `cache:/root/.cache`. These can retain runtime-installed dependencies/download caches, but an existing `venv` volume can also mask dependencies baked into a newer image. Prefer the default or network-only variant for the standard prebuilt image. Do not bind-mount the whole project over `/rest_api`, because doing so can hide the image's build-time `.venv`; none of the provided Compose files mounts the source tree.

ZIP safety limits are application-level operator settings. Values are positive decimal integers; byte limits use bytes and the decoded-character limit uses Unicode code points. They cannot be set by pipeline or preprocessing configuration:

```text
ZIP_MAX_ARCHIVE_BYTES=52428800
ZIP_MAX_ENTRY_BYTES=10485760
ZIP_MAX_ENTRIES=1000
ZIP_MAX_TOTAL_UNCOMPRESSED_BYTES=104857600
ZIP_MAX_TOTAL_DECODED_CHARACTERS=50000000
```

`ZIP_MAX_ENTRY_BYTES` must not exceed `ZIP_MAX_TOTAL_UNCOMPRESSED_BYTES`. The archive setting is also the request-stream cap, so staging and durable publication enforce the same limit.

The current deployment/network boundary is only an operational assumption about who can reach this service. It is not application-level authentication. ZIP ingestion does not accept or persist request ownership fields; authorization for future upload retrieval or deletion remains deferred and no such endpoints are exposed here.

### Providing extra prompt/domain profiles in Docker

Prompt/domain profiles are normal YAML files below `conf/`:

```text
conf/rag/localization/<profile>.yml
conf/query-expansion/profiles/<profile>.yml
conf/query-expansion/ontologies/<ontology>.yml
```

When using the production image, do **not** bind-mount the whole project over `/rest_api`. Instead, mount only the additional profile file or profile directory into the matching `conf/` subdirectory.

Example custom RAG profile file on the host:

```text
./local-conf/rag/localization/fr.yml
```

```yaml
input_variables:
  - summaries
  - question

template: |
  Réponds à la question à partir des SOURCES fournies.
  Réponds toujours en français.

  QUESTION:
  {question}

  SOURCES:
  {summaries}

  RÉPONSE FINALE EN FRANÇAIS:
```

Compose example:

```yaml
services:
  concept-graphs-api:
    image: ghcr.io/onto-med/concept-graphs/concept-graphs-api:<version>
    volumes:
      - ./local-conf/rag/localization/fr.yml:/rest_api/conf/rag/localization/fr.yml:ro
      - ./local-conf/query-expansion/profiles/fr.yml:/rest_api/conf/query-expansion/profiles/fr.yml:ro
      - ./local-conf/query-expansion/ontologies/medical.yml:/rest_api/conf/query-expansion/ontologies/medical.yml:ro
```

`docker run` example:

```bash
docker run --rm -p 9007:9007 \
  -v "$PWD/local-conf/rag/localization/fr.yml:/rest_api/conf/rag/localization/fr.yml:ro" \
  ghcr.io/onto-med/concept-graphs/concept-graphs-api:<version>
```

Use the mounted profile by passing the profile/language in the request, for example:

```json
{
  "language": "fr",
  "prompt_template": {
    "profile": "fr"
  }
}
```

For query expansion, use:

```json
{
  "language": "fr",
  "prompt": {
    "profile": "fr"
  }
}
```

---

## Processes and storage

Most endpoints use a `process` query parameter. A process represents one corpus and its stored artifacts.

If omitted, the process defaults to:

```text
default
```

Example:

```bash
curl "http://localhost:9010/status?process=my_corpus"
```

Pipeline artifacts are stored below the configured file storage directory, defaulting to:

```text
tmp/
```

Each process has its own directory:

```text
tmp/<process>/
```

Typical storage behavior:

| Artifact / data | Stored where |
|---|---|
| Pipeline step pickles | `tmp/<process>/` |
| Graph pickle | `tmp/<process>/<process>_graph.pickle` |
| Phrase embeddings | local pickle and/or Marqo, depending on config |
| Integration metadata | Marqo/vector store when configured |
| Document-addition graph provenance | graph pickle node attributes |
| Document-addition vector provenance | Marqo entry metadata |
| Full documents added through `/graph/document/add` | not currently inserted into the external document server |

Document addition currently updates the graph/vector-store side only:

| Target | Added by document addition? |
|---|---:|
| Concept graph pickle | yes |
| Vector store / Marqo phrase index | yes |
| Existing processed data pickle | no |
| External document index server | no |

---

## Pipeline

### `POST /pipeline`

Starts a full concept-graph pipeline.

The endpoint accepts either:

- `application/json`
- `multipart/form-data`

Documents can come from either:

- an uploaded zip file, or
- an external document server.

### Pipeline query parameters

| Name | Type | Default | Description |
|---|---:|---:|---|
| `process` | string | `default` | Corpus/process name. |
| `language` | string | `en` | Document language, for example `en` or `de`. |
| `skip_present` | boolean | `true` | Reuse already serialized step artifacts where possible. |
| `skip_steps` | string | | Comma-separated steps to skip: `data`, `embedding`, `clustering`, `graph`, `integration`. |
| `return_statistics` | boolean | `false` | If `true`, waits for completion and returns graph statistics. This can take a long time. |

### JSON request

```bash
curl -X POST "http://localhost:9010/pipeline?process=my_corpus&language=en" \
  -H "Content-Type: application/json" \
  -d @conf/pipeline-config_en.json
```

A full JSON config has this general shape:

```json
{
  "name": "my_corpus",
  "language": "en",
  "document_server": {
    "url": "http://localhost",
    "port": 9008,
    "index": "documents",
    "size": 30,
    "other_id": "id",
    "label_key": "label",
    "replace_keys": {
      "text": "content"
    }
  },
  "vectorstore_server": {
    "url": "http://localhost",
    "port": 8882
  },
  "config": {
    "data": {},
    "embedding": {},
    "clustering": {},
    "graph": {}
  }
}
```

### Multipart request

```bash
curl -X POST "http://localhost:9010/pipeline?process=my_corpus&language=en&skip_present=true" \
  -F data=@"./documents.zip" \
  -F data_config=@"./data-config.yaml" \
  -F embedding_config=@"./embedding-config.yaml" \
  -F clustering_config=@"./clustering-config.yaml" \
  -F graph_config=@"./graph-config.yaml" \
  -F vectorstore_server_config=@"./vectorstore-server.yaml"
```

Supported multipart fields:

| Field | Required | Description |
|---|---:|---|
| `data` | conditionally | Zip file containing input text documents. Required unless a document server config is provided. |
| `document_server_config` | conditionally | Config file for loading documents from an external document server. Required unless uploaded data is provided. |
| `vectorstore_server_config` | no | External vector-store config. |
| `labels` | no | Optional labels mapping file. |
| `data_config` | no | Preprocessing config. |
| `embedding_config` | no | Embedding config. |
| `clustering_config` | no | Clustering config. |
| `graph_config` | no | Graph creation config. |

### Pipeline configuration

Get the default configuration:

```bash
curl "http://localhost:9010/pipeline/configuration?default=true&language=en"
```

Get a stored process configuration:

```bash
curl "http://localhost:9010/pipeline/configuration?default=false&process=my_corpus"
```

Available defaults are stored in `conf/`, for example:

```text
conf/pipeline-config_de.json
```

---

## Inspecting pipeline artifacts

### Preprocessing

```bash
curl "http://localhost:9010/preprocessing/statistics?process=my_corpus"
curl "http://localhost:9010/preprocessing/noun_chunks?process=my_corpus"
```

### Embedding

```bash
curl "http://localhost:9010/embedding/statistics?process=my_corpus"
```

### Clustering

```bash
curl "http://localhost:9010/clustering/concepts?process=my_corpus&top_k=15&distance=0.6"
```

Parameters:

| Name | Type | Default | Description |
|---|---:|---:|---|
| `top_k` | integer | `15` | Number of representative phrases per concept. |
| `distance` | number | `0.6` | Cosine distance threshold. |

### Graphs

```bash
curl "http://localhost:9010/graph/statistics?process=my_corpus"
curl "http://localhost:9010/graph/0?process=my_corpus"
curl "http://localhost:9010/graph/0?process=my_corpus&draw=true"
```

Parameters:

| Name | Type | Default | Description |
|---|---:|---:|---|
| `process` | string | `default` | Process name. |
| `draw` | boolean | `false` | Return a rendered graph where supported. |

---

## Adding documents to existing graphs

### `POST /graph/document/add`

Adds one or more documents to an existing process and integrates their phrases into already built graphs.

```bash
curl -X POST "http://localhost:9010/graph/document/add?process=my_corpus" \
  -H "Content-Type: application/json" \
  -d '{
    "language": "en",
    "documents": [
      {
        "id": "doc-001",
        "name": "example.txt",
        "content": "The document text goes here.",
        "label": "optional-label"
      }
    ],
    "vectorstore_server": {
      "url": "http://localhost",
      "port": 8882
    }
  }'
```

Request fields:

| Field | Type | Required | Description |
|---|---|---:|---|
| `language` | string | yes | Document language. |
| `documents` | array | yes | Documents to add. |
| `documents[].id` | string | no | External document ID. If missing, a UUID is generated. |
| `documents[].name` | string | yes | Document name. |
| `documents[].content` | string | yes | Document text. |
| `documents[].label` | string | no | Optional document label. |
| `vectorstore_server` | object | no | Vector-store connection settings. |
| `document_server` | object | no | Currently not used for inserting added documents. |

The endpoint starts an asynchronous document-addition thread.

Check the result:

```bash
curl "http://localhost:9010/graph/document/add/status?process=my_corpus"
```

Document-addition provenance is stored as:

- graph node `documents` attributes in the graph pickle
- `documents` metadata on Marqo/vector-store entries

Example Marqo provenance metadata:

```json
{
  "documents": [
    {
      "id": "doc-001",
      "offsets": [[0, 42]]
    }
  ],
  "source": "document_addition"
}
```

### `DELETE /graph/document/{document_id}`

Removes document provenance from graphs and, where vector-store provenance is available, from Marqo entries.

```bash
curl -X DELETE "http://localhost:9010/graph/document/doc-001?process=my_corpus"
```

Optional query parameters:

| Name | Type | Default | Description |
|---|---:|---:|---|
| `remove_unreferenced_nodes` | boolean | `true` | Remove graph nodes that have no document references after deletion. |
| `delete_unreferenced_embeddings` | boolean | `false` | Delete vector-store entries that have no document provenance after deletion. |

Optional JSON body if vector-store settings are not available from the saved embedding object:

```json
{
  "vectorstore_server": {
    "client_url": "http://localhost:8882",
    "index_name": "my_corpus"
  }
}
```

---

## Process management

List known/running processes:

```bash
curl "http://localhost:9010/processes"
```

Get one process status:

```bash
curl "http://localhost:9010/status?process=my_corpus"
```

Stop a process:

```bash
curl "http://localhost:9010/processes/my_corpus/stop?hard_stop=false"
```

Delete a process and serialized artifacts:

```bash
curl -X DELETE "http://localhost:9010/processes/my_corpus/delete?hard_stop=false"
```

---

## Document server status

Check whether a configured document server is reachable and contains data.

JSON request:

```bash
curl -X POST "http://localhost:9010/status/document-server" \
  -H "Content-Type: application/json" \
  -d '{
    "url": "http://localhost",
    "port": 9008,
    "index": "documents",
    "size": 30
  }'
```

Multipart request:

```bash
curl -X POST "http://localhost:9010/status/document-server" \
  -F document_server_config=@"./document-server-config.yaml"
```

Typical document-server config:

```yaml
url: "http://localhost"
port: 9008
index: "documents"
size: 30
other_id: "id"
label_key: "label"
replace_keys:
  text: content
```

---

## RAG

The API can initialize one active RAG component per process/corpus. Each process uses its own RAG vector-store index named `<process>_rag`.

### `POST /rag/init`

```bash
curl -X POST "http://localhost:9010/rag/init?process=my_corpus&force=false" \
  -H "Content-Type: application/json" \
  -d '{
    "api_key": "",
    "language": "en",
    "vectorstore_server": {
      "url": "http://localhost",
      "port": 8882
    },
    "chatter": {
      "chatter": "src.rag.chatters.blablador.BlabladorChatter"
    },
    "prompt_template": {
      "profile": "en"
    }
  }'
```

Provider-specific OpenAI-compatible request options can be forwarded through the chatter config with `extra_body`, for example to disable model-specific thinking/reasoning when the provider supports it:

```json
{
  "chatter": {
    "model": "alias-fast",
    "temperature": 0.0,
    "extra_body": {
      "chat_template_kwargs": {
        "enable_thinking": false
      }
    }
  }
}
```

The exact `extra_body` shape is provider/model-specific.

RAG prompt profiles are file-based by default:

```text
conf/rag/localization/
  en.yml
  de.yml
```

Each profile contains a `template` and `input_variables`. The built-in variables are `{question}` and `{summaries}`. The old inline request-body shape with `templates` and `input_variables` is still supported for experiments/backwards compatibility; `prompt_template.template` can also override the resolved file profile directly.

Query parameters:

| Name | Type | Default | Description |
|---|---:|---:|---|
| `process` | string | `default` | Process name. |
| `force` | boolean | `false` | Reinitialize/refill the vector-store index even if it already exists. |

If the backing chunk vector store is empty, initialization starts a background task. Check readiness with:

```bash
curl "http://localhost:9010/status/rag?process=my_corpus"
```

### `GET /rag/question`

```bash
curl "http://localhost:9010/rag/question?process=my_corpus&q=What%20is%20this%20corpus%20about%3F"
```

### `POST /rag/question`

Use POST to restrict retrieval to selected document IDs and/or set a chunk limit:

```bash
curl -X POST "http://localhost:9010/rag/question?process=my_corpus&q=What%20does%20document%20A%20say%3F" \
  -H "Content-Type: application/json" \
  -d '{
    "doc_ids": ["doc-001", "doc-002"],
    "limit": 15
  }'
```

Request body fields:

| Field | Type | Default | Description |
|---|---|---:|---|
| `doc_ids` | array of strings | `[]` | Restrict retrieval to selected document IDs. |
| `limit` | integer | `15` | Maximum number of chunks to retrieve. |

Successful response:

```json
{
  "answer": "...",
  "info": "..."
}
```

---

## Query expansion

The API can generate categorized LLM query-expansion candidates and optionally ground them against terminology/source files. The response is backend-neutral JSON; it does not create search-engine queries or expose search-engine-specific methods.

Endpoint:

```text
POST /query-expansion
```

The default implementation uses LangChain and validates the LLM output with Pydantic models. A PydanticAI generator remains available for future/custom use, but is not the default runtime path.

Query-expansion categories are runtime domain-profile identifiers. The built-in medical fallback/profile categories are:

```text
synonym
medication
diagnosis
symptom
procedure
abbreviation
broader_term
narrower_term
related_term
```

Domain prompt profiles and semantic ontologies live in:

```text
conf/query-expansion/profiles/
  medical_en.yml
  medical_de.yml
conf/query-expansion/ontologies/
  medical.yml
```

The profile is selected from `prompt.profile` or, if omitted, falls back to the default domain profile. Profile names are canonicalized to underscore IDs: values such as `medical de`, `medical-de`, and `medical_de` all resolve to `medical_de`; bare language names such as `de` do not imply a medical profile. A profile can reference a semantic ontology with `ontology: medical`. The ontology defines stable IDs and graph constraints; the profile defines prompt text and localized labels/descriptions. IDs remain the stable payload values. Prompt templates and selected category descriptions can also be overridden per request. Clients can inspect API-side profile metadata through:

```text
GET /query-expansion/profiles
GET /query-expansion/profiles/{profile_name}
```

The response keeps the existing `expansions` map for compatibility and can also carry semantic `concepts` and `relations`. Relations use stable medical/domain identifiers such as `equivalent_to`, `related_to`, `may_indicate`, `treated_by`, `investigated_by`, `confirmed_by`, `broader_than`, and `narrower_than`. These describe meaning only; downstream clients decide how to translate them into search, RAG, or UI behavior.

Requests may restrict the mini-ontology used by the LLM with `relations` and `relation_definitions`. Profile metadata includes the applicable backend-neutral relation IDs plus localized descriptions, source/target category constraints, and `default_relations` for clients that pre-populate semantic relation mappings. These defaults are metadata only and do not imply retrieval/query behavior. The service validates generated concepts/relations against the effective ontology/profile/request categories, requested relation IDs, existing concept IDs, and allowed source/target category connections before returning them.

### Adding query-expansion ontologies and profiles

Use an ontology when you need a new semantic vocabulary or relation graph. Use a profile when you need a new language, prompt wording, or localized labels/descriptions for an existing ontology.

Ontology files live under `conf/query-expansion/ontologies/<ontology>.yml` and may contain:

```yaml
categories:
  - id: symptom
  - id: diagnosis
  - id: medication

default_categories:
  - symptom
  - diagnosis

relations:
  - id: may_indicate
    source_categories: [symptom]
    target_categories: [diagnosis]
  - id: treated_by
    source_categories: [diagnosis]
    target_categories: [medication]

default_relations:
  - may_indicate
  - treated_by
```

Profile files live under `conf/query-expansion/profiles/<profile>.yml` and may contain:

```yaml
ontology: medical
language_name: Deutsch

schema_instruction: |
  Gib ausschließlich valides JSON zurück.

prompt_template: |
  Erzeuge Query-Expansion-Kandidaten für: {term}
  Kategorien: {categories_json}
  Relationen: {relations_json}
  {schema_instruction}

category_labels:
  symptom: Symptom
  diagnosis: Diagnose

category_descriptions:
  symptom: Symptome, Zeichen oder klinische Befunde.
  diagnosis: Diagnosen oder diagnostische Entitäten.

relation_labels:
  may_indicate: Kann hinweisen auf
  treated_by: Behandelt durch

relation_descriptions:
  may_indicate: Ein Symptom, Zeichen oder Befund kann auf eine Diagnose hinweisen.
  treated_by: Eine Diagnose oder Erkrankung kann durch ein Medikament behandelt werden.
```

Profile field meanings:

- `ontology`: ontology file stem from `conf/query-expansion/ontologies/`.
- `language_name`: display/prompt language name used by `{language_name}`.
- `schema_instruction`: localized instruction appended to the prompt; should still require the fixed JSON field names.
- `prompt_template`: template for generation. Supported placeholders:
  - `{term}`: the input term from the request.
  - `{language}`: the request language code, for example `de` or `en`.
  - `{language_name}`: the profile's localized language name, for example `Deutsch`.
  - `{limit_per_category}`: requested maximum number of candidates per category.
  - `{categories_json}`: JSON object generated by `src/query_expansion/prompts.py` from the effective request categories and the selected profile's `category_descriptions`. Keys are stable category IDs; values are localized prompt descriptions. Example: `{"symptom": "Symptome, Zeichen oder klinische Befunde.", "diagnosis": "Diagnosen oder diagnostische Entitäten."}`.
  - `{relations_json}`: JSON array generated by `src/query_expansion/prompts.py` from the effective request relation IDs plus ontology `relations` and profile `relation_descriptions`. Each item contains `id`, `source_categories`, `target_categories`, and `description`. Example: `[{"id": "may_indicate", "source_categories": ["symptom"], "target_categories": ["diagnosis"], "description": "Ein Symptom, Zeichen oder Befund kann auf eine Diagnose hinweisen."}]`.
  - `{schema_instruction}`: profile/default instruction describing the required JSON output shape.
- `category_labels` / `relation_labels`: localized UI/display labels keyed by stable ontology IDs. These are returned by profile metadata endpoints for clients/UIs; they are not used as payload IDs.
- `category_descriptions` / `relation_descriptions`: localized prompt/API descriptions keyed by stable ontology IDs. These are the text values injected into `{categories_json}` and `{relations_json}`.

How the effective prompt metadata is assembled:

1. Load the selected profile from `conf/query-expansion/profiles/<profile>.yml`.
2. Load and merge its referenced ontology from `conf/query-expansion/ontologies/<ontology>.yml`.
3. Select request `categories` / `relations`, or fall back to ontology/profile defaults.
4. Validate selected IDs against ontology/profile metadata.
5. Build `{categories_json}` and `{relations_json}` from the selected IDs and localized profile descriptions.

If a profile omits ontology metadata, `src/query_expansion/categories.py` and `src/query_expansion/relations.py` provide built-in medical fallback helpers.

### Blablador example

Prefer passing provider tokens through a header instead of the JSON body:

```bash
curl -X POST "http://localhost:9010/query-expansion" \
  -H "Content-Type: application/json" \
  -H "X-LLM-API-Key: YOUR_BLABLADOR_API_KEY" \
  -d '{
    "term": "Myokardinfarkt",
    "language": "de",
    "categories": ["synonym", "medication", "symptom"],
    "limit_per_category": 5,
    "llm": {
      "model": "alias-fast",
      "options": {
        "provider": "blablador",
        "base_url": "https://api.helmholtz-blablador.fz-juelich.de/v1/",
        "temperature": 0.0
      }
    },
    "grounding": {
      "include_llm_only": true
    }
  }'
```

Accepted API-key headers include:

```text
Authorization: Bearer <token>
X-LLM-API-Key: <token>
X-API-Key: <token>
X-Blablador-API-Key: <token>
```

### Domain profile and prompt override example

Query-expansion profiles under `conf/query-expansion/profiles/` reference semantic ontologies under `conf/query-expansion/ontologies/`. If a request omits `categories`, the selected ontology/profile defaults are used. `src/query_expansion/categories.py` and `src/query_expansion/relations.py` only provide built-in medical fallback helpers for profiles that do not reference ontology metadata.

```json
{
  "term": "Myokardinfarkt",
  "language": "de",
  "categories": ["synonym"],
  "llm": {
    "model": "alias-fast",
    "options": {
      "provider": "blablador"
    }
  },
  "prompt": {
    "profile": "medical_de",
    "category_descriptions": {
      "synonym": "Synonyme, laienverständliche Begriffe und häufige Schreibvarianten."
    }
  }
}
```

Grounding sources are optional. Currently implemented source type:

```json
{
  "name": "local-medical-terms",
  "type": "local",
  "path": "conf/query-expansion/grounding/medical_terms.example.yml"
}
```

Local grounding loads YAML or JSON and exact-matches generated candidates against each entry's `term` and `synonyms` after lowercasing and whitespace normalization. Optional `category` / `categories` metadata restricts grounding to matching category IDs from the selected domain profile.

Example YAML:

```yaml
terms:
  - id: C001
    term: Myokardinfarkt
    synonyms:
      - Herzinfarkt
      - MI
    category: diagnosis

  - id: C002
    term: Aspirin
    synonyms:
      - ASS
      - Acetylsalicylsäure
    category: medication

  - id: C003
    term: Brustschmerz
    synonyms:
      - Thoraxschmerz
    categories:
      - symptom
      - related_term
```

If `category` / `categories` is omitted, the entry can ground candidates from any category. Ungrounded candidates are returned with status `llm_only` unless disabled via grounding options.

---

## Fixture generation for tests

A helper script can run the pipeline on a folder of documents and write fixtures:

```bash
uv run --no-sync python test/data/scripts/run_pipeline_on_folder.py \
  test/data/documents/grascco/ \
  --process grascco \
  --language de \
  --file-storage-dir test/data/results \
  --pipeline-config conf/pipeline-config_de.json \
  --skip-steps integration
```

Useful flags:

| Flag | Description |
|---|---|
| `--pipeline-config` | Full JSON pipeline config. |
| `--skip-present` | Reuse existing artifacts. This is the default. |
| `--no-skip-present` | Recompute artifacts. |
| `--skip-steps integration` | Skip external vector-store integration. |

Current tests use fixtures under:

```text
test/data/results/grascco
```

---

## API overview

Business endpoints are documented in Swagger UI and `api/concept-graphs-api.yml`.

Main endpoint groups:

| Group | Endpoints |
|---|---|
| Pipeline | `POST /pipeline`, `GET /pipeline/configuration` |
| Artifacts | `/preprocessing/*`, `/embedding/*`, `/clustering/*`, `/graph/*` |
| Graph documents | `POST /graph/document/add`, `GET /graph/document/add/status`, `DELETE /graph/document/{document_id}` |
| Processes | `GET /processes`, `GET /status`, `GET /processes/{process}/stop`, `DELETE /processes/{process}/delete` |
| Status | `POST /status/document-server`, `GET /status/rag` |
| RAG | `POST /rag/init`, `GET/POST /rag/question` |
| Query expansion | `POST /query-expansion` |

Documentation/static routes such as `/`, `/openapi`, and static files are intentionally not considered business API endpoints.

---

## Development notes

Code style and linting use Ruff:

```bash
uv run --group test ruff format .
uv run --group test ruff check .
```

Current Ruff rule groups include:

- `E`: pycodestyle errors
- `F`: pyflakes
- `I`: import sorting
- `UP`: pyupgrade modernization

Run the full validation set:

```bash
uv run --group test ruff format .
uv run --group test ruff check .
uv run --no-sync python -m compileall -q main.py src test
uv run --no-sync pytest -q
```

Synchronize project/API/Docker version references with:

```bash
uv run --no-sync python -m src.scripts.set_version 1.3.0
```

Preview or check without writing:

```bash
uv run --no-sync python -m src.scripts.set_version 1.3.0 --dry-run
uv run --no-sync python -m src.scripts.set_version 1.3.0 --check
```

---

## Known limitations

- Pipeline execution can take a long time for large corpora.
- Some operations are asynchronous. Use `/status`, `/processes`, `/graph/document/add/status`, and `/status/rag` to inspect progress.
- RAG state is held in memory per process; it must be reinitialized after an application restart.
- Document addition does not currently insert full documents into the external document server.
- Graph quality depends heavily on corpus size, extracted phrase quality, embedding model, and clustering settings.
- Very small corpora may not produce useful concept clusters or graphs.

---

## References

**[1]** Matthies, F. et al. *Concept Graphs: A Novel Approach for Textual Analysis of Medical Documents.* In: Röhrig, R. et al., editors. Studies in Health Technology and Informatics. IOS Press; 2023. Available from: https://ebooks.iospress.nl/doi/10.3233/SHTI230710

**[2]** NetworkX: https://networkx.org/

**[3]** Dianati, N. *Unwinding the hairball graph: Pruning algorithms for weighted complex networks.* Physical Review E. 2016;93(1). Available from: https://link.aps.org/doi/10.1103/PhysRevE.93.012304

**[4]** Chapman, Bridewell, Hanbury, Cooper, Buchanan. *NegEx - A Simple Algorithm for Identifying Negated Findings and Diseases in Discharge Summaries.* https://doi.org/10.1006/jbin.2001.1029
