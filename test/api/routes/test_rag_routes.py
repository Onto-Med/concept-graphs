"""Strict question contract with generated artifacts, no provider or source lookups."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from flask import Flask

from src.api.context import ActiveRAG
from src.api.routes import rag as routes
from src.api.routes.status import create_status_blueprint
from src.rag.index_state import IndexState
from src.rag.provenance import MAX_BODY_BYTES, MAX_REFERENCES, flatten, source_key, identity
from src.rag.rag import RAG

REF = {"dataSourceId": "source-a", "index": "concrete-001", "documentId": "es-id"}
BINDING = {"kind": "server", "dataSourceId": "source-a", "index": "mutable-alias"}


def hit(ref=REF, text="source passage"):
    return {"text": text, "doc_id": "display-id-NOT-es-id", "doc_name": "Plain source name",
            **flatten({"reference": ref}, BINDING)}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    storage = SimpleNamespace(file_storage_dir=tmp_path)
    directory = tmp_path / "corpus"
    directory.mkdir()
    for suffix in ("pickle", "spacy"):
        (directory / f"corpus_data.{suffix}").write_bytes(b"trusted generated fixture; not deserialized")
    (directory / "input.json").write_text(json.dumps(BINDING))
    store = Mock()
    store.index_name = "corpus_rag"
    store.document_count.return_value = 2
    store.is_filled.return_value = True
    store.completion_identity.return_value = "generated-store"
    store.get_chunks.return_value = [hit(), hit(text="another passage")]
    model = Mock()
    model.language = "de"
    model.documents_from.side_effect = lambda docs, concat_by=None: RAG.documents_from(model, docs, concat_by=concat_by)
    model.get_rag_language.return_value = "en"
    model.build_and_invoke.return_value = (True, "answer [0] and [1]")
    active = ActiveRAG(rag=model, vectorstore=store, process="corpus", ready=True)
    rag = SimpleNamespace(active_by_process={"corpus": active})
    state = IndexState(storage, "corpus", store)
    state.write("complete", 2)
    monkeypatch.setattr(routes, "extract_text_from_highlights", lambda chunks, **kw: (
        [], [h["text"] for h in chunks], [dict(h) for h in chunks]))
    app = Flask(__name__)
    app.register_blueprint(routes.create_rag_blueprint(rag, SimpleNamespace(threads={}), storage, None))
    app.register_blueprint(create_status_blueprint(app, rag, storage))
    return SimpleNamespace(client=app.test_client(), active=active, model=model, store=store,
                           directory=directory, state=state)


def post(s, body, query="q=question"):
    return s.client.post("/rag/question?process=corpus&" + query, json=body)


@pytest.mark.parametrize("body", [
    {}, None, [], {"scope": "unknown"}, {"scope": "documents"},
    {"scope": "documents", "documentReferences": None},
    {"scope": "documents", "documentReferences": "id"},
    {"scope": "documents", "documentReferences": ["id"]},
    {"scope": "corpus", "documentReferences": []},
    {"scope": "corpus", "documentReferences": None},
    *[{"scope": "corpus", key: []} for key in ("doc_ids", "docIds", "id", "ids", "limit", "filter")],
    *[{"scope": "documents", "documentReferences": [{**REF, key: value}]}
      for key, value in (("index", " "), ("documentId", 1), ("dataSourceId", ""), ("extra", "x"))],
    {"scope": "documents", "documentReferences": [{"index": "a", "documentId": "b"}]},
])
def test_invalid_post_never_retrieves_or_prompts(setup, body):
    assert post(setup, body).status_code == 400
    setup.store.get_chunks.assert_not_called()
    setup.model.build_and_invoke.assert_not_called()


@pytest.mark.parametrize("url,kwargs", [
    ("q=", {}), ("q=%20%20", {}), ("q=a&q=b", {}), ("q=a&question=b", {}),
    ("q=a&doc_ids=x", {}), ("q=a&scope=documents", {}), ("q=a&limit=1", {}),
    ("q=a", {"json": {"scope": "corpus"}}), ("q=a", {"content_type": "application/json"}),
])
def test_invalid_get_matrix(setup, url, kwargs):
    response = setup.client.get("/rag/question?process=corpus&" + url, **kwargs)
    assert response.status_code == 400
    assert set(response.json) == {"code", "message"}
    setup.store.get_chunks.assert_not_called()


@pytest.mark.parametrize("kwargs", [{"data": "{}", "content_type": "text/plain"},
                                  {"data": "{bad", "content_type": "application/json"}])
def test_bad_post_content(setup, kwargs):
    assert setup.client.post("/rag/question?process=corpus&q=a", **kwargs).status_code == 400
    setup.store.get_chunks.assert_not_called()


def test_payload_and_cardinality_bounds_are_explicit(setup):
    response = setup.client.post("/rag/question?process=corpus&q=a", data=b"x" * (MAX_BODY_BYTES + 1), content_type="application/json")
    assert response.status_code == 413
    assert post(setup, {"scope": "documents", "documentReferences": [REF] * (MAX_REFERENCES + 1)}).status_code == 400
    setup.store.get_chunks.assert_not_called()


def test_empty_allowlist_is_localized_without_retrieval_or_llm(setup):
    response = post(setup, {"scope": "documents", "documentReferences": []})
    assert response.json == {"answer": "Keine Quelle die ich finden kann.", "scope": "documents", "retrievalOutcome": "no_sources", "citations": []}
    setup.store.get_chunks.assert_not_called()
    setup.model.build_and_invoke.assert_not_called()


@pytest.mark.parametrize("restricted", [False, True])
def test_no_hits_no_llm(setup, restricted):
    setup.store.get_chunks.return_value = []
    response = post(setup, {"scope": "documents", "documentReferences": [REF]}) if restricted else setup.client.get("/rag/question?process=corpus&q=a")
    assert response.status_code == 200 and response.json["retrievalOutcome"] == "no_sources"
    setup.model.build_and_invoke.assert_not_called()


def test_exact_alias_and_dedup_and_repeated_passages(setup):
    unindexed = {**REF, "index": "not-yet-indexed-concrete", "documentId": "other"}
    response = post(setup, {"scope": "documents", "documentReferences": [REF, REF, unindexed]})
    assert response.status_code == 200
    payload = response.json
    assert set(payload) == {"answer", "scope", "retrievalOutcome", "citations"}
    assert payload["retrievalOutcome"] == "sources_found"
    citations = payload["citations"]
    assert len(citations) == 2 and len({c["id"] for c in citations}) == 2
    assert [c["reference"] for c in citations] == [REF, REF]
    assert [c["snippet"] for c in citations] == ["source passage", "another passage"]
    assert [c["marker"] for c in citations] == ["[0]", "[1]"]
    assert all("offset" not in str(c) for c in citations)
    setup.model.documents_from.assert_called_once()
    assert setup.model.documents_from.call_args.kwargs == {"concat_by": None}
    setup.store.get_chunks.assert_called_once_with("question", filter_by={"sourcekey": sorted([source_key(identity(REF)), source_key(identity(unindexed))])}, limit=15)


@pytest.mark.parametrize("bad", [
    {**REF, "dataSourceId": "other-source"},
])
def test_binding_rejects_foreign_datasource_without_retrieval(setup, bad):
    assert post(setup, {"scope": "documents", "documentReferences": [bad]}).status_code == 409
    setup.store.get_chunks.assert_not_called()


@pytest.mark.parametrize("change", ["foreign", "unbound", "missing", "conflict", "malformed", "late_bad"])
def test_every_passage_is_validated_before_llm_not_dropped(setup, change):
    bad = hit({**REF, "documentId": "not-allowed"})
    if change == "unbound":
        bad = {"text": "unbound", **flatten({"doc_index": 1}, None)}
    elif change == "missing":
        bad = {"text": "missing"}
    elif change == "conflict":
        bad = {**hit(), "sourcekey": "0" * 64}
    elif change == "malformed":
        bad = {**hit(), "sourcedocumentid": " "}
    setup.store.get_chunks.return_value = [hit(), bad]
    if change == "late_bad":
        setup.store.get_chunks.return_value = [hit()] * 15 + [bad]
    assert post(setup, {"scope": "documents", "documentReferences": [REF]}).status_code == 409
    setup.model.build_and_invoke.assert_not_called()


def test_unindexed_allowlist_yields_no_sources(setup):
    setup.store.get_chunks.return_value = []
    response = post(setup, {"scope": "documents", "documentReferences": [{**REF, "index": "other-index"}]})
    assert response.status_code == 200 and response.json["citations"] == []
    setup.model.build_and_invoke.assert_not_called()


def test_capability_ready_and_unknown_and_changed_evidence(setup):
    assert setup.client.get("/status/rag?process=corpus").json["supportsExactDocumentScope"] is True
    unknown = setup.client.get("/status/rag?process=unknown")
    assert unknown.status_code == 404 and unknown.json["supportsExactDocumentScope"] is False
    assert setup.client.get("/rag/question?process=unknown&q=a").status_code == 404
    (setup.directory / "corpus_data.spacy").write_bytes(b"changed generated fixture")
    status = setup.client.get("/status/rag?process=corpus").json
    assert status["active"] is False and status["supportsExactDocumentScope"] is False
    assert post(setup, {"scope": "documents", "documentReferences": []}).status_code == 409
    setup.model.build_and_invoke.assert_not_called()


def test_notready_and_status_inspection_are_safe(setup):
    setup.active.ready = False
    assert post(setup, {"scope": "corpus"}).status_code == 409
    setup.active.ready = True
    setup.store.is_filled.side_effect = RuntimeError("SECRET private URL")
    status = setup.client.get("/status/rag?process=corpus")
    assert status.json["active"] is False and status.json["supportsExactDocumentScope"] is False
    assert "SECRET" not in status.text and "private" not in status.text


@pytest.mark.parametrize("failure", ["false", "exception", "retrieval"])
def test_errors_are_non2xx_safe_not_normal_answers(setup, failure, caplog):
    if failure == "false":
        setup.model.build_and_invoke.return_value = (False, "SECRET private URL")
    elif failure == "exception":
        setup.model.build_and_invoke.side_effect = RuntimeError("SECRET private URL")
    else:
        setup.store.get_chunks.side_effect = RuntimeError("SECRET private URL")
    response = post(setup, {"scope": "corpus"})
    assert response.status_code == (409 if failure == "retrieval" else 500)
    assert set(response.json) == {"code", "message"}
    assert "SECRET" not in response.text + caplog.text
    assert "private" not in response.text + caplog.text


def test_thousands_of_valid_references_are_not_truncated(setup):
    refs = [{**REF, "documentId": f"id-{i}"} for i in range(2400)]
    setup.store.get_chunks.return_value = []
    assert post(setup, {"scope": "documents", "documentReferences": refs}).status_code == 200
    assert len(setup.store.get_chunks.call_args.kwargs["filter_by"]["sourcekey"]) == 2400


@pytest.mark.parametrize("body", ['{"scope":"documents","scope":"corpus"}',
    '{"scope":"documents","documentReferences":[],"documentReferences":null}'])
def test_duplicate_json_properties_are_rejected(setup, body):
    response = setup.client.post("/rag/question?process=corpus&q=a", data=body, content_type="application/json")
    assert response.status_code == 400
    setup.store.get_chunks.assert_not_called()


def test_extraction_without_usable_text_skips_llm(setup):
    setup.store.get_chunks.return_value = [hit(text="  ")]
    response = post(setup, {"scope": "corpus"})
    assert response.status_code == 200 and response.json["retrievalOutcome"] == "no_sources"
    setup.model.build_and_invoke.assert_not_called()


@pytest.mark.parametrize("kind", ["upload", "unbound"])
def test_corpus_honest_nonserver_citations_and_no_exact_capability(setup, kind):
    upload = {"uploadId": "upload", "documentId": "doc"}
    binding = {"kind": "zip", "uploadId": "upload"} if kind == "upload" else None
    if binding:
        (setup.directory / "input.json").write_text(json.dumps(binding))
    else:
        (setup.directory / "input.json").unlink()
    metadata = {"upload_reference": upload} if kind == "upload" else {"doc_index": 0}
    setup.store.get_chunks.return_value = [{"text": "passage", **flatten(metadata, binding)}]
    IndexState(setup.state.storage, "corpus", setup.store).write("complete", 2)
    response = post(setup, {"scope": "corpus"})
    assert response.status_code == 200
    citation = response.json["citations"][0]
    assert "reference" not in citation
    assert citation.get("uploadReference") == (upload if kind == "upload" else None)
    status = setup.client.get("/status/rag?process=corpus").json
    assert status["active"] is True and status["supportsExactDocumentScope"] is False
    assert post(setup, {"scope": "documents", "documentReferences": [REF]}).status_code == 409
    setup.store.get_chunks.reset_mock()
    setup.model.build_and_invoke.reset_mock()
    empty = post(setup, {"scope": "documents", "documentReferences": []})
    assert empty.status_code == 200 and empty.json["retrievalOutcome"] == "no_sources"
    setup.store.get_chunks.assert_not_called()
    setup.model.build_and_invoke.assert_not_called()


def test_state_change_during_retrieval_refuses_before_prompt(setup):
    def retrieve(*args, **kwargs):
        (setup.directory / "corpus_data.spacy").write_bytes(b"changed generated during retrieval")
        return [hit()]
    setup.store.get_chunks.side_effect = retrieve
    assert post(setup, {"scope": "corpus"}).status_code == 409
    setup.model.build_and_invoke.assert_not_called()


def test_reference_whitespace_is_not_silently_rewritten(setup):
    spaced = {**REF, "documentId": " es-id "}
    setup.store.get_chunks.return_value = []
    assert post(setup, {"scope": "documents", "documentReferences": [REF, spaced]}).status_code == 200
    assert set(setup.store.get_chunks.call_args.kwargs["filter_by"]["sourcekey"]) == {source_key(identity(REF)), source_key(identity(spaced))}


def test_binding_change_invalidates_unchanged_count_and_settings(setup):
    (setup.directory / "input.json").write_text(json.dumps({**BINDING, "dataSourceId": "different"}))
    assert post(setup, {"scope": "corpus"}).status_code == 409
    assert setup.client.get("/status/rag?process=corpus").json["active"] is False
    setup.store.get_chunks.assert_not_called()
