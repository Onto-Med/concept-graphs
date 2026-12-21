---
type: Module
title: src.gui package
description: Optional Streamlit client for operating the Concept Graphs Flask API.
tags: [module, gui, streamlit, api-client]
status: draft
generated: { by: pi-agent/gpt-5.5, at: 2026-09-01T00:00:00Z }
sources:
  - id: gui-app
    resource: /src/gui/app.py
    title: Streamlit application
  - id: gui-client
    resource: /src/gui/api_client.py
    title: GUI API client
---

# Responsibility

`src.gui` provides an optional Streamlit frontend for human operation of an already-running Concept Graphs Flask API. It is intentionally a thin client and does not import or mutate pipeline internals directly.

# Main screens

The GUI is organized into four tabs:

1. **Pipeline**: load default or process-specific pipeline configuration, edit the advanced JSON payload, choose document-server or ZIP-upload input, start `/pipeline`, and poll `/status` with a progress bar inferred from pipeline step statuses.
2. **Graphs**: inspect `/graph/statistics`, load individual `/graph/{id}` payloads, render a local NetworkX/SVG overview, or display the API's `draw=true` interactive HTML response.
3. **RAG**: initialize `/rag/init` with session-only provider credentials/configuration and ask `/rag/question` with explicit corpus or exact document-reference scope. Documents submission requires active local exact-scope capability, never falls back to corpus, and preserves `[]` as no sources.
4. **Query Expansion**: send `/query-expansion` requests with LLM provider settings, session-only API key headers, API-backed domain profile selection via `GET /query-expansion/profiles`, category selection from the selected profile, backend-neutral relation selection, per-relation mini-ontology controls for source categories, target categories, and descriptions, optional local grounding source configurations, request preview, and separated result views for expansions, concepts, relations, and raw JSON.

# API response rendering

`POST /rag/init` returns a JSON string, not an object. The HTTP client decodes it once into a Python string; the RAG initialization display uses `st.text`, not `st.json` (which treats strings as JSON source). Structured payloads still use `st.json`. API error payloads use the same string/structured distinction. The API shape and client decoding contract are unchanged.

The initialization message acknowledges startup, not indexing completion. Check `GET /status/rag?process=<process>` for readiness; the sidebar API connection check only requests `/openapi` and does not establish RAG readiness. Local regression coverage: `.venv/bin/python -m pytest -q test/gui/test_rag_response_display.py` (mocked indexing/HTTP/Streamlit, no remote access).

# Typed RAG answers

The client sends `{scope}` or `{scope: documents, documentReferences: [...]}`; legacy document IDs, client chunk limits and JSON-string `info` are removed. The RAG tab accepts an exact-reference JSON array and displays typed answer/citation names/snippets as plain text with reference metadata. Repeated same-document passages stay separate. There is no original-document-opening UI or precise highlighting claim: even reference-bearing citations are displayed without invented links; unbound citations remain honestly non-openable. Citation association is not a grounding proof. Current source authorization still belongs to the trusted integration; local capability grants no permissions. Initialization JSON-string rendering via `show_api_response` is unchanged.

# Runtime assumptions

The Flask API must be running separately. The Streamlit sidebar stores a configurable API base URL, process name, language, process listing, stop, and delete controls. Provider API keys are entered as password fields and only used for the active Streamlit session/request.

# Dependencies

The optional `gui` dependency group adds `streamlit` and `requests`. Existing project dependencies provide `networkx`, used by the local SVG graph renderer.
