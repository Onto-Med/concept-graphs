"""Offline exact identity, schema, grouping and bounded SDK retrieval coverage."""

import copy
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import spacy
from spacy.tokens import Doc

from src.api.services.rag_vectorstore import initialize_chunk_vectorstore
from src.rag.embedding_stores.marqo import MarqoChunkEmbeddingStore
from src.rag.index_state import IndexState
from src.rag.provenance import (PROVENANCE_FIELDS, ProvenanceError, flatten, grouping_identity,
                                identity, passage_source, source_key, validate_index_settings)
from src.rag.text_splitters import PreprocessedSpacyTextSplitter

REF = {"dataSourceId": "source", "index": "concrete-a", "documentId": "es-id"}
BINDING = {"kind": "server", "dataSourceId": "source", "index": "alias"}


def settings(monkeypatch):
    factory = Mock()
    monkeypatch.setattr("src.api.services.rag_vectorstore.locate", lambda path: factory)
    initialize_chunk_vectorstore("process", None)
    return factory.from_config.call_args.kwargs["index_settings"]


def make_doc(nlp, text, doc_index, reference=None, upload=None):
    for key in ("doc_id", "doc_index", "reference", "upload_reference", "doc_name"):
        if not Doc.has_extension(key):
            Doc.set_extension(key, default=None)
    doc = nlp(text)
    doc._.doc_id = "same-display-id"
    doc._.doc_index = doc_index
    doc._.doc_name = "source.txt"
    doc._.reference = reference
    doc._.upload_reference = upload
    return doc


def groups(docs, binding=None):
    return list(PreprocessedSpacyTextSplitter(chunk_size=100, chunk_overlap=0).split_preprocessed_sentences(
        docs, "doc_id", keep_metadata=["doc_id", "reference", "upload_reference", "doc_index"],
        grouping_identity=lambda doc: grouping_identity(doc, binding)))


def test_exact_identity_separates_same_display_ids_and_preserves_es_identity():
    nlp = spacy.blank("en")
    docs = [make_doc(nlp, "alpha", 0, REF), make_doc(nlp, "beta", 1, {**REF, "index": "concrete-b"}),
            make_doc(nlp, "gamma", 2, {**REF, "documentId": "different-es-id"})]
    result = groups(docs, BINDING)
    assert [chunks for chunks, meta in result] == [["alpha"], ["beta"], ["gamma"]]
    assert len({flatten(meta, BINDING)["sourcekey"] for _, meta in result}) == 3
    assert flatten(result[0][1], BINDING)["sourcedocumentid"] == "es-id"


def test_upload_namespaces_and_unbound_groups_never_merge():
    nlp = spacy.blank("en")
    upload = {"uploadId": "u", "documentId": "es-id"}
    bound = {"kind": "zip", "uploadId": "u"}
    result = groups([make_doc(nlp, "first", 0, upload=upload),
                     make_doc(nlp, "second", 1, upload={**upload, "documentId": "other"})], bound)
    assert len(result) == 2
    flat = flatten(result[0][1], bound)
    assert passage_source(flat, bound) == {"uploadReference": upload}
    assert flat["sourcekey"] != source_key(identity(REF))
    unknown = groups([make_doc(nlp, "one", 0), make_doc(nlp, "two", 1), make_doc(nlp, "three", 1)])
    assert [chunks for chunks, meta in unknown] == [["one"], ["two\n\nthree"]]
    assert passage_source(flatten(unknown[0][1], None), None) == {}
    with pytest.raises(ProvenanceError):
        groups([make_doc(nlp, "bound", 0, REF), make_doc(nlp, "missing", 1)], BINDING)


@pytest.mark.parametrize("reference,upload", [({}, None), ({**REF, "index": " "}, None),
    (REF, {}), (REF, {"uploadId": "u", "documentId": "d"}), (None, {"uploadId": "u"})])
def test_malformed_or_conflicting_provenance_is_not_missing(reference, upload):
    with pytest.raises(ProvenanceError):
        identity(reference, upload)


def test_unbound_missing_grouping_identity_refused():
    doc = make_doc(spacy.blank("en"), "unknown", None)
    with pytest.raises(ProvenanceError):
        groups([doc])


@pytest.mark.parametrize("which", ["selected", "actual"])
@pytest.mark.parametrize("bad", ["legacy", "sourcekey_type", "sourcekey_filter", "text_type", "tensor", "duplicate"])
def test_selected_and_actual_schema_validation(monkeypatch, which, bad):
    good = settings(monkeypatch)
    value = copy.deepcopy(good)
    if bad == "legacy":
        value["allFields"] = [f for f in value["allFields"] if f["name"] not in PROVENANCE_FIELDS]
    elif bad == "tensor":
        value["tensorFields"] = []
    elif bad == "duplicate":
        value["allFields"].append(value["allFields"][0])
    else:
        field = next(f for f in value["allFields"] if f["name"] == ("text" if bad == "text_type" else "sourcekey"))
        field["features" if bad == "sourcekey_filter" else "type"] = [] if bad == "sourcekey_filter" else "int"
    store = MarqoChunkEmbeddingStore.__new__(MarqoChunkEmbeddingStore)
    store._config = value if which == "selected" else good
    store._index_name = "index"
    store._client = Mock()
    store._client.index.return_value.get_settings.return_value = good if which == "selected" else value
    with pytest.raises(ProvenanceError):
        store.validate_contract()
    with pytest.raises(ProvenanceError):
        validate_index_settings(value)


def test_custom_selected_settings_are_preserved_on_force(monkeypatch):
    custom = settings(monkeypatch)
    custom["model"] = "custom-model"
    custom["normalizeEmbeddings"] = False
    captured = Mock()
    monkeypatch.setattr("src.api.services.rag_vectorstore.locate", lambda path: captured)
    initialize_chunk_vectorstore("process", {"index_settings": custom}, force_init=True)
    assert captured.from_config.call_args.kwargs["index_settings"] == custom
    store = MarqoChunkEmbeddingStore.__new__(MarqoChunkEmbeddingStore)
    store._config, store._index_name, store._client = custom, "index", Mock()
    store.reset_index()
    store._client.create_index.assert_called_once_with(index_name="index", settings_dict=custom)


def test_one_ranked_bounded_sourcekey_prefilter_call():
    store = MarqoChunkEmbeddingStore.__new__(MarqoChunkEmbeddingStore)
    store._index_name, store._client = "index", Mock()
    search = store._client.index.return_value.search
    search.return_value = {"hits": [{"text": "passage"}]}
    keys = [source_key(identity(REF)), "f" * 64]
    assert store.get_chunks("q", {"sourcekey": keys}, limit=15) == [{"text": "passage"}]
    search.assert_called_once_with("q", search_method="HYBRID", limit=15,
                                   hybrid_parameters={"alpha": 0.6},
                                   filter_string="(" + " OR ".join("sourcekey:" + k for k in keys) + ")")
    search.reset_mock()
    assert store.get_chunks("q", {"sourcekey": []}) == []
    search.assert_not_called()
    for bad in ({"doc_id": ["untrusted"]}, {}, {"sourcekey": ["x OR secret:*"]}, {"sourcekey": None}):
        with pytest.raises(ValueError):
            store.get_chunks("q", bad)
    search.assert_not_called()


def test_v1_marker_refused_even_when_settings_and_identity_unchanged(tmp_path):
    directory = tmp_path / "process"
    directory.mkdir()
    for suffix in ("pickle", "spacy"):
        (directory / f"process_data.{suffix}").write_bytes(b"trusted generated")
    store = SimpleNamespace(completion_identity=lambda: "store", validate_contract=lambda: None)
    state = IndexState(SimpleNamespace(file_storage_dir=tmp_path), "process", store)
    state.write("complete", 1)
    marker = json.loads(state.path.read_text())
    assert marker["version"] == 2 and state.matches_complete(1)
    marker["version"] = 1
    state.path.write_text(json.dumps(marker))
    assert not state.matches_complete(1)
