"""Offline completion/retry coverage using generated artifact stats and fake stores."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from flask import Flask
from requests.exceptions import ReadTimeout

from src.api.context import ActiveRAG
from src.api.routes import rag as routes
from src.api.routes.status import create_status_blueprint
from src.api.services import rag_vectorstore as service
from src.rag.index_state import IndexState, marker_path, store_identity, write_marker
from src.rag.text_splitters import PreprocessedSpacyTextSplitter


class Store:
    confirms_chunk_acceptance = True
    index_name = "basic_nlp_rag"

    def __init__(self):
        self.count = 0
        self.settings = {"type": "structured", "model": "model-one"}
        self.requested_settings = dict(self.settings)
        self.endpoint = "http://user:SECRET@private-host:8882/path?key=SECRET"
        self.reset = Mock(side_effect=self._reset)
        self.upsert = Mock(side_effect=self._upsert)

    def validate_contract(self):
        pass

    def completion_identity(self):
        return store_identity(self.endpoint, self.index_name, self.requested_settings, self.settings)

    def document_count(self):
        return self.count

    def is_filled(self):
        return self.count > 0

    def reset_index(self):
        self.reset()

    def _reset(self):
        self.count = 0

    def add_chunks(self, chunks):
        self.upsert(chunks)

    def _upsert(self, chunks):
        self.count += len(chunks)


@pytest.fixture
def setup(monkeypatch, tmp_path):
    storage = SimpleNamespace(file_storage_dir=tmp_path)
    directory = tmp_path / "basic_nlp"
    directory.mkdir()
    for suffix in ("pickle", "spacy"):
        (directory / f"basic_nlp_data.{suffix}").write_bytes(b"trusted generated fixture; not a pickle")
    store = Store()
    rag = SimpleNamespace(active_by_process={})
    processes = SimpleNamespace(threads={})
    pipeline = SimpleNamespace(active_objects={})
    prepared = SimpleNamespace(count=91, metadata={"doc_id": "private-id", "doc_index": 0})

    class Splitter:
        def __init__(self, chunk_size=400, chunk_overlap=100):
            pass

        def split_preprocessed_sentences(self, documents, **kwargs):
            return [(["private document SECRET"] * prepared.count, prepared.metadata)]

    monkeypatch.setattr(service, "PreprocessedSpacyTextSplitter", Splitter)
    monkeypatch.setattr(service.FactoryLoader, "with_active_objects", Mock(return_value=SimpleNamespace(processed_docs=[object()])))
    monkeypatch.setattr(routes, "initialize_chunk_vectorstore", Mock(return_value=store))
    chatter = SimpleNamespace(language="en")
    chatter.with_prompt = Mock(return_value=chatter)
    monkeypatch.setattr(routes, "RAG", SimpleNamespace(with_chatter=Mock(return_value=chatter)))

    class InlineThread:
        def __init__(self, target, target_args, target_kwargs, **kwargs):
            self.target, self.args, self.kwargs = target, target_args, target_kwargs
            self.return_value = None

        def is_alive(self):
            return False

        def start(self):
            assert processes.threads["rag_fill_vectorstore_basic_nlp"] is self
            self.return_value = self.target(*self.args, **self.kwargs)

    monkeypatch.setattr(routes, "StoppableThread", InlineThread)

    def client():
        app = Flask(__name__)
        app.register_blueprint(routes.create_rag_blueprint(rag, processes, storage, pipeline))
        app.register_blueprint(create_status_blueprint(app, rag, storage))
        return app.test_client()

    return SimpleNamespace(
        storage=storage, store=store, rag=rag, processes=processes,
        prepared=prepared, client=client, path=marker_path(storage, "basic_nlp"), directory=directory,
    )


def init(s, force=False):
    return s.client().post(f"/rag/init?process=basic_nlp&force={str(force).lower()}", json={"language": "en", "api_key": "SECRET"})


def status(s):
    return s.client().get("/status/rag?process=basic_nlp").json


def test_fresh_completion_then_cold_restart_reuse(setup):
    s = setup
    assert init(s).status_code == 200
    record = json.loads(s.path.read_text())
    assert record["state"] == "complete" and record["expected_count"] == 91
    assert status(s)["active"] is True
    assert s.store.count == 91
    s.rag.active_by_process.clear()
    s.processes.threads.clear()
    assert init(s).json == "Initialized RAG component."
    s.store.reset.assert_not_called()
    s.store.upsert.assert_called_once()
    assert status(s)["active"] is True
    for private in ("SECRET", "private", "user", "http", "document", "chatter", "api_key"):
        assert private not in s.path.read_text()


@pytest.mark.parametrize("splitter_config,expected", [
    (None, (400, 100, "doc_id", ["doc_id", "doc_name", "reference", "upload_reference", "doc_index"])),
    ({"chunk_size": 80, "chunk_overlap": 12, "doc_metadata_key": "custom_doc_key",
      "keep_metadata": ["doc_id", "doc_index"]}, (80, 12, "custom_doc_key", ["doc_id", "doc_index"])),
])
def test_fill_forwards_inherited_splitter_kwargs(setup, monkeypatch, splitter_config, expected):
    s = setup
    constructed = []
    split_options = []

    class InheritedSplitter(PreprocessedSpacyTextSplitter):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            constructed.append(self)

        def split_preprocessed_sentences(self, documents, **kwargs):
            split_options.append(kwargs)
            return [(["generated passage"] * s.prepared.count, s.prepared.metadata)]

    monkeypatch.setattr(service, "PreprocessedSpacyTextSplitter", InheritedSplitter)
    s.rag.active_by_process["basic_nlp"] = ActiveRAG(rag=None, vectorstore=s.store, process="basic_nlp")
    options = {} if splitter_config is None else {"splitter": dict(splitter_config)}
    assert service.fill_chunk_vectorstore(
        "basic_nlp", s.rag, s.storage, SimpleNamespace(active_objects={}), **options,
    )
    assert len(constructed) == len(split_options) == 1
    assert (constructed[0]._chunk_size, constructed[0]._chunk_overlap) == expected[:2]
    assert split_options[0]["doc_metadata_key"] == expected[2]
    assert split_options[0]["keep_metadata"] == expected[3]
    assert callable(split_options[0]["grouping_identity"])
    s.store.reset.assert_not_called()


@pytest.mark.parametrize("alive", [True, False])
def test_guard_uses_liveness_not_false_result(setup, alive):
    s = setup
    thread = SimpleNamespace(return_value=False, is_alive=lambda: alive)
    s.processes.threads["rag_fill_vectorstore_basic_nlp"] = thread
    response = init(s)
    assert response.status_code == (202 if alive else 200)
    assert s.store.upsert.call_count == (0 if alive else 1)
    if alive:
        assert not s.path.exists()
    else:
        assert status(s)["active"] is True


@pytest.mark.parametrize("marker", ["missing", "malformed", "failed", "incomplete"])
def test_nonempty_unverified_is_refused_without_mutation(setup, marker):
    s = setup
    s.store.count = 64
    if marker == "malformed":
        s.path.write_text("{broken")
    elif marker != "missing":
        IndexState(s.storage, "basic_nlp", s.store).write(marker, 91)
    before = s.path.read_bytes() if s.path.exists() else None
    assert init(s).status_code == 409
    assert (s.path.read_bytes() if s.path.exists() else None) == before
    s.store.reset.assert_not_called()
    s.store.upsert.assert_not_called()
    state = status(s)
    assert state["active"] is False and state["vectorstore_filled"] is True
    assert state["initializing"] is False
    assert "unverified" in state["error"]
    assert s.client().get("/rag/question?process=basic_nlp&q=test").status_code == 409


@pytest.mark.parametrize("change", ["endpoint", "index", "settings", "artifact", "count"])
def test_old_completion_identity_or_count_mismatch_cannot_activate(setup, change):
    s = setup
    s.store.count = 91
    IndexState(s.storage, "basic_nlp", s.store).write("complete", 91)
    if change == "endpoint":
        s.store.endpoint = "http://other-host:8882"
    elif change == "index":
        s.store.index_name = "other_rag"
    elif change == "settings":
        s.store.settings["model"] = "model-two"
    elif change == "artifact":
        (s.directory / "basic_nlp_data.spacy").write_bytes(b"changed generated fixture")
    else:
        s.store.count = 64
    assert init(s).status_code == 409
    s.store.reset.assert_not_called()
    s.store.upsert.assert_not_called()
    assert status(s)["active"] is False


@pytest.mark.parametrize("failure", ["count", "transport", "split", "zero", "artifact_change"])
def test_failed_attempt_cannot_be_activated_by_late_partial_writes(setup, failure, monkeypatch):
    s = setup
    if failure == "count":
        s.store.upsert.side_effect = lambda chunks: setattr(s.store, "count", 64)
    elif failure == "transport":
        s.store.upsert.side_effect = ReadTimeout("private SECRET")
    elif failure == "split":
        service.FactoryLoader.with_active_objects.side_effect = RuntimeError("private SECRET")
    elif failure == "zero":
        s.prepared.count = 0
    else:
        def mutate(chunks):
            s.store.count = len(chunks)
            (s.directory / "basic_nlp_data.spacy").write_bytes(b"changed during ingestion")
        s.store.upsert.side_effect = mutate
    assert init(s).status_code == 200  # Acknowledges attempt, not completion.
    assert status(s)["active"] is False
    assert status(s)["initializing"] is False
    assert json.loads(s.path.read_text())["state"] == "failed"
    if failure == "count":
        assert json.loads(s.path.read_text())["expected_count"] == 91
    s.store.count = 64  # Simulate arrival after a client-side failure.
    s.rag.active_by_process.clear()
    s.processes.threads.clear()
    before = s.store.upsert.call_count
    assert init(s).status_code == 409
    assert s.store.upsert.call_count == before
    s.store.reset.assert_not_called()
    assert status(s)["active"] is False


@pytest.mark.parametrize("reset_failure", [False, True])
def test_force_invalidates_old_ready_and_marker_before_single_reset(setup, reset_failure):
    s = setup
    s.store.count = 64
    old = ActiveRAG(rag=None, vectorstore=s.store, process="basic_nlp", ready=True)
    s.rag.active_by_process["basic_nlp"] = old
    IndexState(s.storage, "basic_nlp", s.store).write("complete", 64)

    def reset():
        assert not old.ready
        assert not s.rag.active_by_process["basic_nlp"].ready
        assert json.loads(s.path.read_text())["state"] == "incomplete"
        if reset_failure:
            raise RuntimeError("private SECRET")
        s.store.count = 0
    s.store.reset.side_effect = reset
    assert init(s, force=True).status_code == 200
    s.store.reset.assert_called_once()
    assert status(s)["active"] is (not reset_failure)
    assert status(s)["initializing"] is False
    assert json.loads(s.path.read_text())["state"] == ("failed" if reset_failure else "complete")
    assert "SECRET" not in s.path.read_text()
    if reset_failure:
        s.store.upsert.assert_not_called()


def test_initial_marker_write_failure_prevents_reset_or_upsert(setup, monkeypatch):
    s = setup
    s.store.count = 64
    IndexState(s.storage, "basic_nlp", s.store).write("complete", 64)
    monkeypatch.setattr(routes, "write_marker", Mock(side_effect=OSError("private SECRET")))
    assert init(s, force=True).status_code == 500
    s.store.reset.assert_not_called()
    s.store.upsert.assert_not_called()


def test_atomic_replace_failure_preserves_record_and_cleans_temporary(setup, monkeypatch):
    s = setup
    write_marker(s.path, "failed")
    before = s.path.read_bytes()
    monkeypatch.setattr("src.rag.index_state.os.replace", Mock(side_effect=OSError("fixture")))
    with pytest.raises(OSError):
        write_marker(s.path, "complete", "identity", 91)
    assert s.path.read_bytes() == before
    assert sorted(p.name for p in s.directory.iterdir()) == [
        "basic_nlp_data.pickle", "basic_nlp_data.spacy", "rag-index-state.json",
    ]


def test_secret_config_changes_are_not_part_of_store_identity():
    left = store_identity("http://user:SECRET@host:8882?token=SECRET", "index", {"modelAuth": {"token": "SECRET"}, "model": "public"}, {})
    right = store_identity("http://other:DIFFERENT@host:8882", "index", {"modelAuth": {"token": "DIFFERENT"}, "model": "public"}, {})
    assert left == right


def test_refused_config_b_preserves_config_a_completion_for_reuse(setup):
    s = setup
    assert init(s).status_code == 200
    before = s.path.read_bytes()
    s.store.requested_settings["model"] = "requested-model-b"
    assert init(s).status_code == 409
    assert status(s)["active"] is False
    assert s.path.read_bytes() == before
    s.store.reset.assert_not_called()
    s.store.upsert.assert_called_once()
    s.store.requested_settings["model"] = "model-one"
    assert init(s).json == "Initialized RAG component."
    assert status(s)["active"] is True
    assert s.path.read_bytes() == before
    s.store.upsert.assert_called_once()
    s.store.reset.assert_not_called()


@pytest.mark.parametrize("phase", ["chatter", "prompt"])
def test_nonmutating_provider_failure_preserves_completion_for_corrected_reuse(setup, phase):
    s = setup
    assert init(s).status_code == 200
    before = s.path.read_bytes()
    constructor = routes.RAG.with_chatter
    failing = constructor if phase == "chatter" else constructor.return_value.with_prompt
    failing.side_effect = RuntimeError("private SECRET")
    assert init(s).status_code == 500
    assert status(s)["active"] is False
    assert status(s)["initializing"] is False
    assert s.path.read_bytes() == before
    s.store.reset.assert_not_called()
    s.store.upsert.assert_called_once()
    failing.side_effect = None
    assert init(s).json == "Initialized RAG component."
    assert status(s)["active"] is True
    assert s.path.read_bytes() == before
    s.store.upsert.assert_called_once()
    s.store.reset.assert_not_called()


def test_failed_empty_attempt_can_retry_without_force(setup):
    s = setup
    s.store.upsert.side_effect = ReadTimeout("private SECRET")
    assert init(s).status_code == 200
    assert json.loads(s.path.read_text())["state"] == "failed"
    assert s.store.count == 0
    s.store.upsert.side_effect = s.store._upsert
    assert init(s).status_code == 200
    assert status(s)["active"] is True
    s.store.reset.assert_not_called()


def test_force_store_construction_failure_invalidates_before_construction(setup, monkeypatch):
    s = setup
    old = ActiveRAG(rag=None, vectorstore=s.store, process="basic_nlp", ready=True)
    s.rag.active_by_process["basic_nlp"] = old
    s.store.count = 91
    IndexState(s.storage, "basic_nlp", s.store).write("complete", 91)

    def fail(*args, **kwargs):
        assert not old.ready
        assert json.loads(s.path.read_text())["state"] == "incomplete"
        raise RuntimeError("private SECRET")
    monkeypatch.setattr(routes, "initialize_chunk_vectorstore", fail)
    assert init(s, force=True).status_code == 500
    assert not old.ready and not old.initializing
    assert json.loads(s.path.read_text())["state"] == "failed"
    s.store.reset.assert_not_called()


def test_missing_source_evidence_on_nonempty_index_refuses_safely(setup):
    s = setup
    s.store.count = 64
    (s.directory / "basic_nlp_data.spacy").unlink()
    assert init(s).status_code == 409
    assert status(s)["active"] is False
    s.store.reset.assert_not_called()
    s.store.upsert.assert_not_called()


def test_store_without_bulk_confirmation_cannot_complete(setup):
    s = setup
    s.store.confirms_chunk_acceptance = False
    assert init(s).status_code == 200
    assert status(s)["active"] is False
    assert json.loads(s.path.read_text())["state"] == "failed"
    s.store.upsert.assert_not_called()


def test_thread_start_failure_leaves_failed_not_pending(setup, monkeypatch):
    s = setup
    thread = Mock()
    thread.start.side_effect = RuntimeError("private SECRET")
    monkeypatch.setattr(routes, "StoppableThread", Mock(return_value=thread))
    assert init(s).status_code == 500
    assert not s.processes.threads
    assert status(s)["active"] is False
    assert not status(s)["initializing"]
    assert json.loads(s.path.read_text())["state"] == "failed"


@pytest.mark.parametrize("metadata", [{"doc_index": 0}, {"reference": {}},
    {"reference": {"dataSourceId": "foreign", "index": "concrete", "documentId": "d"}}])
def test_server_initialization_requires_complete_bound_retained_provenance(setup, metadata):
    s = setup
    (s.directory / "input.json").write_text(json.dumps({"kind": "server", "dataSourceId": "source", "index": "alias"}))
    s.prepared.metadata = metadata
    assert init(s).status_code == 200  # async acknowledgment only
    state = status(s)
    assert state["active"] is False and state["supportsExactDocumentScope"] is False
    assert "complete valid retained references" in state["error"]
    assert json.loads(s.path.read_text())["state"] == "failed"
    s.store.upsert.assert_not_called()


def test_v1_nonempty_refusal_preserves_marker_then_explicit_force_rebuild(setup):
    s = setup
    s.store.count = 91
    state = IndexState(s.storage, "basic_nlp", s.store)
    state.write("complete", 91)
    record = json.loads(s.path.read_text())
    record["version"] = 1
    s.path.write_text(json.dumps(record))
    before = s.path.read_bytes()
    assert init(s).status_code == 409 and s.path.read_bytes() == before
    s.store.reset.assert_not_called()
    s.store.upsert.assert_not_called()
    assert init(s, force=True).status_code == 200
    assert status(s)["active"] is True
    assert json.loads(s.path.read_text())["version"] == 2
    s.store.reset.assert_called_once()
