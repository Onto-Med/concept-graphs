"""Exercise RAG failure lifecycle/status with generated chunks and a mocked SDK."""

import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from flask import Flask
from marqo.errors import BackendTimeoutError, MarqoWebError
from requests.exceptions import HTTPError, ReadTimeout

from src.api.context import ActiveRAG
from src.api.routes.status import create_status_blueprint
from src.api.services import rag_vectorstore as service
from src.rag.embedding_stores.marqo import MarqoChunkEmbeddingStore
from src.rag.provenance import flatten


class FakeSplitter:
    def __init__(self, chunk_size=400, chunk_overlap=100):
        pass

    def split_preprocessed_sentences(self, documents, **kwargs):
        return [(["private document"], {"doc_id": "private-id", "doc_index": 0})]


@pytest.mark.parametrize("outcome", [
    "rejected", "missing", "transport", "stats", "count", "empty", "success",
    "read_timeout", "sdk_timeout", "sdk_http", "http_error", "unsafe_metadata",
])
def test_fill_bulk_outcomes_update_status_without_leaking(monkeypatch, tmp_path, caplog, outcome):
    store = MarqoChunkEmbeddingStore.__new__(MarqoChunkEmbeddingStore)
    store._index_name = "basic_nlp_rag"
    store._client = Mock()
    store.completion_identity = Mock(return_value="public-store-identity")
    store.validate_contract = Mock()
    artifact_dir = tmp_path / "basic_nlp"
    artifact_dir.mkdir()
    for suffix in ("pickle", "spacy"):
        (artifact_dir / f"basic_nlp_data.{suffix}").write_bytes(b"generated trusted fixture; never deserialized")
    sdk_index = store._client.index.return_value
    sdk_index.add_documents.return_value = {
        "errors": False, "items": [{"_id": "private-id", "status": 201}]
    }
    count = 0 if outcome == "empty" else 1
    sdk_index.get_stats.side_effect = [
        {"numberOfDocuments": 0}, {"numberOfDocuments": count},
        {"numberOfDocuments": count}, {"numberOfDocuments": count},
    ]
    if outcome == "rejected":
        sdk_index.add_documents.return_value = {
            "errors": True,
            "items": [{"status": 400, "code": "invalid_argument", "error": "private SECRET"}],
        }
    elif outcome == "missing":
        sdk_index.add_documents.return_value = None
    elif outcome == "transport":
        sdk_index.add_documents.side_effect = RuntimeError("credential=SECRET private text")
    elif outcome in {"read_timeout", "sdk_timeout", "sdk_http", "http_error", "unsafe_metadata"}:
        exceptions = {
            "read_timeout": ReadTimeout("private URL credential=SECRET"),
            "sdk_timeout": BackendTimeoutError("private URL credential=SECRET"),
            "sdk_http": MarqoWebError(
                "private body SECRET", status_code=503, code="internal",
            ),
            "http_error": HTTPError(
                "private URL SECRET",
                response=SimpleNamespace(status_code=502, text="private SECRET", headers={"secret": "SECRET"}),
            ),
            "unsafe_metadata": MarqoWebError(
                "private SECRET", status_code="SECRET", code="private SECRET",
            ),
        }
        sdk_index.add_documents.side_effect = exceptions[outcome]
        sdk_index.get_stats.side_effect = [
            {"numberOfDocuments": 0}, {"numberOfDocuments": 64}, {"numberOfDocuments": 64},
        ]
    elif outcome == "stats":
        sdk_index.get_stats.side_effect = [
            {"numberOfDocuments": 0}, RuntimeError("SECRET private server URL"),
            {"numberOfDocuments": 1}, {"numberOfDocuments": 1},
        ]
    elif outcome == "count":
        sdk_index.get_stats.side_effect = [
            {"numberOfDocuments": 0}, RuntimeError("SECRET private server URL"),
            {"numberOfDocuments": 1}, {"numberOfDocuments": 1},
        ]
    # No index reset/delete, DATA loading, splitting libraries, or external artifacts.
    monkeypatch.setattr(store, "reset_index", Mock())
    monkeypatch.setattr(service, "PreprocessedSpacyTextSplitter", FakeSplitter)
    monkeypatch.setattr(
        service.FactoryLoader, "with_active_objects",
        Mock(return_value=SimpleNamespace(processed_docs=[object()])),
    )
    active = ActiveRAG(rag=None, vectorstore=store, process="basic_nlp")
    rag = SimpleNamespace(active_by_process={"basic_nlp": active})
    with caplog.at_level(logging.INFO):
        result = service.fill_chunk_vectorstore(
            "basic_nlp", rag, SimpleNamespace(file_storage_dir=str(tmp_path)),
            SimpleNamespace(active_objects={}),
        )
    sdk_index.add_documents.assert_called_once_with(
        documents=[{"text": "private document", "chunk_index": 0, "doc_id": "private-id", **flatten({"doc_index": 0}, None)}],
        client_batch_size=64,
    )
    assert result is (outcome == "success")
    assert active.initializing is False
    assert active.ready is (outcome == "success")
    assert (active.error is None) is (outcome == "success")
    assert "SECRET" not in caplog.text
    assert "private" not in caplog.text
    if outcome not in {"success", "empty", "stats", "count"}:
        assert "Submitted" not in caplog.text
    if outcome != "success":
        stage = "verification" if outcome in {"stats", "count", "empty"} else "submission"
        assert f"during {stage}:" in active.error
    expected_diagnostics = {
        "transport": "exception_class=RuntimeError",
        "stats": "exception_class=RuntimeError",
        "count": "exception_class=RuntimeError",
        "read_timeout": "exception_class=ReadTimeout;",
        "sdk_timeout": "exception_class=BackendTimeoutError status_code=500 code=backend_timeout_error",
        "sdk_http": "exception_class=MarqoWebError status_code=503 code=internal",
        "http_error": "exception_class=HTTPError status_code=502",
        "unsafe_metadata": "exception_class=MarqoWebError;",
    }
    if outcome in expected_diagnostics:
        assert expected_diagnostics[outcome] in active.error
        assert expected_diagnostics[outcome] in caplog.text
    assert ("Finished RAG indexing" in caplog.text) is (outcome == "success")

    app = Flask(__name__)
    app.register_blueprint(create_status_blueprint(app, rag, SimpleNamespace(file_storage_dir=str(tmp_path))))
    response = app.test_client().get("/status/rag?process=basic_nlp")
    assert response.status_code == 200
    assert response.json["active"] is (outcome == "success")
    assert response.json["initializing"] is False
    assert response.json["error"] == active.error
    if outcome in {"read_timeout", "sdk_timeout", "sdk_http", "http_error", "unsafe_metadata"}:
        assert response.json["vectorstore_filled"] is True
        assert response.json["vectorstore_document_count"] == 64
    assert "SECRET" not in response.get_data(as_text=True)
    assert "private" not in response.get_data(as_text=True)
