"""Pure generated-data checks for the durable completion fingerprint."""

from types import SimpleNamespace
from unittest.mock import Mock

from src.api.services.rag_vectorstore import initialize_chunk_vectorstore
from src.rag.index_state import IndexState, store_identity
from src.rag.embedding_stores.marqo import MarqoChunkEmbeddingStore


def test_actual_settings_and_requested_settings_both_bind_identity():
    endpoint = "http://host:8882"
    identity = store_identity(endpoint, "index", {"model": "one"}, {"model": "one"})
    assert identity != store_identity(endpoint, "index", {"model": "two"}, {"model": "one"})
    assert identity != store_identity(endpoint, "index", {"model": "one"}, {"model": "two"})


def test_splitter_and_artifact_stats_bind_completion(tmp_path):
    directory = tmp_path / "process"
    directory.mkdir()
    for suffix in ("pickle", "spacy"):
        (directory / f"process_data.{suffix}").write_bytes(b"generated")
    store = SimpleNamespace(completion_identity=lambda: "store", validate_contract=lambda: None)
    storage = SimpleNamespace(file_storage_dir=tmp_path)
    state = IndexState(storage, "process", store)
    state.write("complete", 91)
    assert state.matches_complete(91)
    assert not state.matches_complete(64)
    assert not state.matches_complete(True)
    assert not IndexState(storage, "process", store, {"chunk_size": 123}).matches_complete(91)
    (directory / "process_data.pickle").write_bytes(b"changed generated")
    assert not state.unchanged()
    assert not IndexState(storage, "process", store).matches_complete(91)


def test_store_construction_never_resets_before_attempt_marker(monkeypatch):
    factory = Mock()
    store = factory.from_config.return_value
    store.is_filled.return_value = True
    monkeypatch.setattr("src.api.services.rag_vectorstore.locate", Mock(return_value=factory))
    initialize_chunk_vectorstore("process", {"url": "http://host", "port": 8882}, force_init=True)
    assert factory.from_config.call_args.kwargs["force_init"] is False
    store.reset_index.assert_not_called()


def test_explicit_worker_reset_applies_selected_settings_once():
    store = MarqoChunkEmbeddingStore.__new__(MarqoChunkEmbeddingStore)
    store._index_name = "index"
    store._config = {"type": "structured", "model": "selected-model"}
    store._client = Mock()
    store.reset_index()
    store._client.delete_index.assert_called_once_with("index", wait_for_readiness=True)
    store._client.create_index.assert_called_once_with(index_name="index", settings_dict=store._config)
