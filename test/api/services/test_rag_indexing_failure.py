"""Exercise RAG failure lifecycle/status with generated chunks and a mocked SDK."""

import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from flask import Flask

from src.api.context import ActiveRAG
from src.api.routes.status import create_status_blueprint
from src.api.services import rag_vectorstore as service
from src.rag.embedding_stores.marqo import MarqoChunkEmbeddingStore


class FakeSplitter:
    def __init__(self, chunk_size=400, chunk_overlap=100):
        pass

    def split_preprocessed_sentences(self, documents, **kwargs):
        return [(["private document"], {"doc_id": "private-id"})]


@pytest.mark.parametrize("outcome", ["rejected", "missing", "transport", "stats", "count", "empty", "success"])
def test_fill_bulk_outcomes_update_status_without_leaking(monkeypatch, tmp_path, caplog, outcome):
    store = MarqoChunkEmbeddingStore.__new__(MarqoChunkEmbeddingStore)
    store._index_name = "basic_nlp_rag"
    store._client = Mock()
    sdk_index = store._client.index.return_value
    sdk_index.add_documents.return_value = {
        "errors": False, "items": [{"_id": "private-id", "status": 201}]
    }
    sdk_index.get_stats.return_value = {"numberOfDocuments": 0 if outcome == "empty" else 1}
    if outcome == "rejected":
        sdk_index.add_documents.return_value = {
            "errors": True,
            "items": [{"status": 400, "code": "invalid_argument", "error": "private SECRET"}],
        }
    elif outcome == "missing":
        sdk_index.add_documents.return_value = None
    elif outcome == "transport":
        sdk_index.add_documents.side_effect = RuntimeError("credential=SECRET private text")
    elif outcome == "stats":
        sdk_index.get_stats.side_effect = [
            RuntimeError("SECRET private server URL"),
            {"numberOfDocuments": 1}, {"numberOfDocuments": 1},
        ]
    elif outcome == "count":
        sdk_index.get_stats.side_effect = [
            {"numberOfDocuments": 1}, RuntimeError("SECRET private server URL"),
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
    assert result is (outcome == "success")
    assert active.initializing is False
    assert active.ready is (outcome == "success")
    assert (active.error is None) is (outcome == "success")
    assert "SECRET" not in caplog.text
    assert "private" not in caplog.text
    if outcome in {"rejected", "missing", "transport"}:
        assert "Submitted" not in caplog.text
    assert ("Finished RAG indexing" in caplog.text) is (outcome == "success")

    app = Flask(__name__)
    app.register_blueprint(create_status_blueprint(app, rag))
    response = app.test_client().get("/status/rag?process=basic_nlp")
    assert response.status_code == 200
    assert response.json["active"] is (outcome == "success")
    assert response.json["initializing"] is False
    assert "SECRET" not in response.get_data(as_text=True)
    assert "private" not in response.get_data(as_text=True)
