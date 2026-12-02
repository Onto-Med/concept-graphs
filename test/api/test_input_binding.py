import json
import threading
from io import BytesIO
from types import SimpleNamespace

import pytest
from flask import Flask

from src.api.pipeline import run_complete_pipeline
from src.api.pipeline_support.models import PipelineRequestData
from src.api.pipeline_support.request_data import (
    parse_json_pipeline_request,
    parse_multipart_pipeline_request,
)
from src.api.request_parsing import parse_pipeline_config_json
from src.api.routes.pipeline import create_pipeline_blueprint
from src.api.services.input_binding import (
    InputBindingConflictError,
    InputBindingError,
    ensure_server_binding,
    persist_zip_binding,
    preflight_fresh_zip,
    read_process_binding,
    validate_input_binding,
)
from src.pipeline.status import PipelineQueryParams


def _query(process="proc"):
    return PipelineQueryParams(process, "en", True, [], False)


def _part(value, mimetype="application/json"):
    return BytesIO(json.dumps(value).encode("utf-8")), "input.json", mimetype


@pytest.mark.parametrize(
    "value",
    [
        None,
        [],
        "server",
        {},
        {"kind": "server", "dataSourceId": "source"},
        {"kind": "server", "dataSourceId": "source", "index": "idx", "extra": 1},
        {"kind": "server", "dataSourceId": None, "index": "idx"},
        {"kind": "server", "dataSourceId": 1, "index": "idx"},
        {"kind": "server", "dataSourceId": " ", "index": "idx"},
        {"kind": "server", "dataSourceId": "source", "index": "\t"},
        {"kind": "zip", "uploadId": "caller"},
    ],
)
def test_binding_schema_rejects_null_missing_nonscalar_blank_and_extra(value):
    with pytest.raises(InputBindingError):
        validate_input_binding(value)


def test_json_server_binding_preserves_exact_strings():
    value = {
        "kind": "server",
        "dataSourceId": ' source\\"雪 ',
        "index": " idx\\path\n ",
    }
    parsed = parse_pipeline_config_json(
        {"input": value, "document_server": {"password": "secret"}, "config": {}}
    )
    with Flask(__name__).app_context():
        request_data, error = parse_json_pipeline_request(parsed, _query())

    assert error is None
    assert request_data.input_binding == value
    assert request_data.document_server_config["dataSourceId"] == value["dataSourceId"]
    assert request_data.document_server_config["index"] == value["index"]



@pytest.mark.parametrize("field", ["dataSourceId", "index"])
def test_json_rejects_conflicting_document_server_duplicates(field):
    binding = {"kind": "server", "dataSourceId": "source", "index": "idx"}
    document_server = {field: "different"}
    parsed = parse_pipeline_config_json(
        {"input": binding, "document_server": document_server, "config": {}}
    )
    with Flask(__name__).app_context():
        request_data, error = parse_json_pipeline_request(parsed, _query())
    assert request_data is None
    assert error[1] == 400
    assert f"document_server.{field}" in error[0].json["error"]
    assert "exactly match" in error[0].json["error"]


def test_json_rejects_zip_kind():
    parsed = parse_pipeline_config_json(
        {"input": {"kind": "zip"}, "document_server": {}, "config": {}}
    )
    with Flask(__name__).app_context():
        request_data, error = parse_json_pipeline_request(parsed, _query())
    assert request_data is None
    assert error[1] == 400


def test_multipart_accepts_exact_json_input_part_for_both_fresh_kinds(tmp_path):
    app = Flask(__name__)
    app.config["ZIP_MAX_ARCHIVE_BYTES"] = 100
    context = SimpleNamespace(app=app, storage=SimpleNamespace(file_storage_dir=tmp_path))

    with app.test_request_context(
        "/pipeline",
        method="POST",
        data={"input": _part({"kind": "zip"}), "data": (BytesIO(b"zip"), "a.zip")},
    ):
        zip_data, error = parse_multipart_pipeline_request(context, _query())
    assert error is None
    assert zip_data.input_binding == {"kind": "zip"}
    zip_data.data.unlink()

    server_binding = {"kind": "server", "dataSourceId": "source", "index": "idx"}
    with app.test_request_context(
        "/pipeline",
        method="POST",
        data={
            "input": _part(server_binding),
            "document_server_config": (BytesIO(b"url: http://docs\n"), "docs.yaml"),
        },
    ):
        server_data, error = parse_multipart_pipeline_request(context, _query())
    assert error is None
    assert server_data.document_server_config["dataSourceId"] == "source"
    assert server_data.document_server_config["index"] == "idx"


@pytest.mark.parametrize(
    "data, message",
    [
        ({"data": (BytesIO(b"zip"), "a.zip")}, "exactly one input"),
        (
            {"input": _part({"kind": "zip"}, "text/plain"), "data": (BytesIO(b"zip"), "a.zip")},
            "application/json",
        ),
        (
            {
                "input": _part({"kind": "server", "dataSourceId": "s", "index": "i"}),
                "data": (BytesIO(b"zip"), "a.zip"),
                "document_server_config": (BytesIO(b"{}"), "docs.yaml"),
            },
            "forbids a data",
        ),
        (
            {
                "input": _part({"kind": "zip"}),
                "data": (BytesIO(b"zip"), "a.zip"),
                "document_server_config": (BytesIO(b"dataSourceId: s"), "docs.yaml"),
            },
            "forbids document_server",
        ),
    ],
)
def test_multipart_rejects_missing_wrong_type_and_ambiguous_sources(tmp_path, data, message):
    app = Flask(__name__)
    context = SimpleNamespace(app=app, storage=SimpleNamespace(file_storage_dir=tmp_path))
    with app.test_request_context("/pipeline", method="POST", data=data):
        request_data, error = parse_multipart_pipeline_request(context, _query())
    assert request_data is None
    assert error[1] == 400
    assert message in error[0].json["error"]
    assert not (tmp_path / ".tmp_streams").exists()


@pytest.mark.parametrize("field", ["dataSourceId", "index"])
def test_multipart_rejects_conflicting_document_server_duplicates(tmp_path, field):
    app = Flask(__name__)
    context = SimpleNamespace(
        app=app, storage=SimpleNamespace(file_storage_dir=tmp_path)
    )
    binding = {"kind": "server", "dataSourceId": "source", "index": "idx"}
    with app.test_request_context(
        "/pipeline",
        method="POST",
        data={
            "input": _part(binding),
            "document_server_config": (
                BytesIO(f"{field}: different\n".encode()),
                "docs.yaml",
            ),
        },
    ):
        request_data, error = parse_multipart_pipeline_request(context, _query())
    assert request_data is None
    assert error[1] == 400
    assert f"document_server.{field}" in error[0].json["error"]


def test_canonical_atomic_binding_preserves_escaping_and_excludes_secrets(tmp_path):
    binding = {"kind": "server", "dataSourceId": ' a"\\雪 ', "index": "line\nindex"}
    ensure_server_binding(tmp_path, "proc", binding)

    path = tmp_path / "proc" / "input.json"
    assert path.read_bytes().endswith(b"\n")
    assert json.loads(path.read_text(encoding="utf-8")) == binding
    assert "password" not in path.read_text(encoding="utf-8")
    assert read_process_binding(tmp_path, "proc") == binding
    assert list(path.parent.glob(".input.json.*.tmp")) == []


def test_atomic_failure_cleans_temporary_file(monkeypatch, tmp_path):
    import src.api.services.input_binding as module

    monkeypatch.setattr(
        module.os,
        "link",
        lambda *_: (_ for _ in ()).throw(OSError("fail")),
    )
    with pytest.raises(OSError, match="fail"):
        ensure_server_binding(
            tmp_path,
            "proc",
            {"kind": "server", "dataSourceId": "s", "index": "i"},
        )
    assert list((tmp_path / "proc").iterdir()) == []


def test_concurrent_conflicting_creation_never_replaces_winner(monkeypatch, tmp_path):
    import src.api.services.input_binding as module

    original_link = module.os.link
    barrier = threading.Barrier(2)

    def synchronized_link(source, destination):
        barrier.wait(timeout=5)
        return original_link(source, destination)

    monkeypatch.setattr(module.os, "link", synchronized_link)
    bindings = [
        {"kind": "server", "dataSourceId": "source", "index": "one"},
        {"kind": "server", "dataSourceId": "source", "index": "two"},
    ]
    errors = []

    def create(binding):
        try:
            ensure_server_binding(tmp_path, "proc", binding)
        except Exception as exc:  # captured for assertion across worker threads
            errors.append(exc)

    threads = [threading.Thread(target=create, args=(binding,)) for binding in bindings]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert all(not thread.is_alive() for thread in threads)
    assert len(errors) == 1
    assert isinstance(errors[0], InputBindingConflictError)
    assert read_process_binding(tmp_path, "proc") in bindings
    assert list((tmp_path / "proc").glob(".input.json.*.tmp")) == []


def test_resume_requires_identical_valid_binding_and_fails_closed_for_artifacts(tmp_path):
    first = {"kind": "server", "dataSourceId": "s", "index": "i"}
    ensure_server_binding(tmp_path, "proc", first)
    ensure_server_binding(tmp_path, "proc", first)
    with pytest.raises(InputBindingConflictError):
        ensure_server_binding(tmp_path, "proc", {**first, "index": "other"})

    (tmp_path / "missing").mkdir()
    (tmp_path / "missing" / "cache.pickle").write_bytes(b"cache")
    with pytest.raises(InputBindingConflictError, match="no valid input"):
        ensure_server_binding(tmp_path, "missing", first)

    (tmp_path / "invalid").mkdir()
    (tmp_path / "invalid" / "input.json").write_text("{}", encoding="utf-8")
    (tmp_path / "invalid" / "cache.pickle").write_bytes(b"cache")
    with pytest.raises(InputBindingConflictError, match="missing or invalid"):
        ensure_server_binding(tmp_path, "invalid", first)


def test_fresh_zip_binding_uses_generated_id_and_cannot_resume(tmp_path):
    preflight_fresh_zip(tmp_path, "proc")
    binding = persist_zip_binding(tmp_path, "proc", "generated")
    assert binding == {"kind": "zip", "uploadId": "generated"}
    assert read_process_binding(tmp_path, "proc") == binding
    with pytest.raises(InputBindingConflictError):
        preflight_fresh_zip(tmp_path, "proc")


def test_json_rejects_reserved_config_input_before_pipeline_work(tmp_path):
    from main import create_app

    app = create_app(
        file_storage_dir=str(tmp_path / "artifacts"),
        upload_storage_dir=str(tmp_path / "uploads"),
        logging_setup_tuples=[],
    )
    response = app.test_client().post(
        "/pipeline",
        json={
            "input": {"kind": "server", "dataSourceId": "s", "index": "i"},
            "document_server": {},
            "config": {"input": {}},
        },
    )
    assert response.status_code == 400
    assert "config.input is reserved" in response.json["error"]
    assert not (tmp_path / "artifacts" / "input.json").exists()


def test_stored_configuration_transport_exposes_only_top_level_binding(monkeypatch):
    import src.api.routes.pipeline as routes

    binding = {"kind": "server", "dataSourceId": "source", "index": "idx"}
    monkeypatch.setattr(
        routes,
        "load_configs",
        lambda **kwargs: {"language": "en", "input": binding, "config": {"data": {}}},
    )
    app = Flask(__name__)
    app.register_blueprint(
        create_pipeline_blueprint(
            app,
            SimpleNamespace(),
            SimpleNamespace(),
            SimpleNamespace(file_storage_dir="unused"),
        )
    )
    response = app.test_client().get(
        "/pipeline/configuration?default=false&process=proc"
    )
    assert response.status_code == 200
    assert response.json == {
        "name": "proc",
        "language": "en",
        "input": binding,
        "config": {"data": {}},
    }
    assert "password" not in response.get_data(as_text=True)


@pytest.mark.parametrize("request_format", ["json", "multipart"])
def test_server_posts_reload_and_reject_unsafe_resume(monkeypatch, tmp_path, request_format):
    from functools import partial

    from main import create_app
    import src.api.pipeline as orchestration
    import src.api.pipeline_support.steps as steps
    import src.api.services.configuration as configuration
    from src.pipeline.base import BaseUtil
    from src.pipeline.status import StepsName

    binding = {"kind": "server", "dataSourceId": "source-雪", "index": "reports-current"}
    artifacts = tmp_path / "artifacts"
    events = []

    class SyntheticProcessor:
        # Exercise the real YAML configuration methods without constructing NLP processors.
        read_config = BaseUtil.read_config
        read_stored_config = BaseUtil.read_stored_config
        file_storage_path = BaseUtil.file_storage_path
        default_config = property(lambda self: {})
        sub_config_names = property(lambda self: [])
        necessary_config_keys = property(lambda self: [])

        def __init__(self, app, file_storage, step_name):
            self._app = app
            self._file_storage = file_storage
            self.process_step = step_name
            self.config = {}

        def has_process(self, process):
            return (self._file_storage / process / "cache.json").exists()

        def read_labels(self, labels):
            pass

        def read_data(self, data, **kwargs):
            assert data == [{"text": "synthetic document"}]

    for name, step_name in [
        ("PreprocessingUtil", StepsName.DATA),
        ("PhraseEmbeddingUtil", StepsName.EMBEDDING),
        ("ClusteringUtil", StepsName.CLUSTERING),
        ("GraphCreationUtil", StepsName.GRAPH),
        ("ConceptGraphIntegrationUtil", StepsName.INTEGRATION),
    ]:
        monkeypatch.setattr(
            configuration, name, partial(SyntheticProcessor, step_name=step_name)
        )
    monkeypatch.setattr(
        steps,
        "pipeline_process_definitions",
        lambda vector_store, data: [
            (StepsName.DATA, partial(SyntheticProcessor, step_name=StepsName.DATA),
             data.data_config, None)
        ],
    )

    def load_documents(context, query, data):
        events.append("documents")
        assert read_process_binding(artifacts, query.process_name) == binding
        assert data.document_server_config["dataSourceId"] == binding["dataSourceId"]
        assert data.document_server_config["index"] == binding["index"]
        data.data = [{"text": "synthetic document"}]

    real_prepare = steps.prepare_pipeline_processes

    def prepare(*args):
        events.append("prepare")
        return real_prepare(*args)

    def load_cache(**kwargs):
        events.append("cache")
        assert kwargs["step"] == StepsName.DATA
        # A JSON marker stands in for cached artifacts; never deserialize a pickle.
        return object()

    def start_thread(*args):
        events.append("thread")
        return None

    monkeypatch.setattr(orchestration, "load_data_from_document_server", load_documents)
    # Normalization normally probes Marqo even for default settings.
    monkeypatch.setattr(orchestration, "normalize_vector_store_config", lambda config: None)
    monkeypatch.setattr(orchestration, "prepare_pipeline_processes", prepare)
    monkeypatch.setattr(steps.FactoryLoader, "load", load_cache)
    monkeypatch.setattr(orchestration, "start_pipeline_thread", start_thread)

    def new_app():
        return create_app(
            file_storage_dir=str(artifacts),
            upload_storage_dir=str(tmp_path / "uploads"),
            logging_setup_tuples=[],
        )

    def post(app, requested_binding):
        if request_format == "json":
            return app.test_client().post(
                "/pipeline?process=proc",
                json={
                    "input": requested_binding,
                    "document_server": {},
                    "config": {"data": {"marker": "stored-雪"}},
                },
            )
        return app.test_client().post(
            "/pipeline?process=proc",
            data={
                "input": _part(requested_binding),
                "document_server_config": (BytesIO(b"{}"), "docs.yaml"),
                "data_config": (BytesIO("marker: stored-雪\n".encode()), "data.yaml"),
            },
        )

    first_app = new_app()
    response = post(first_app, binding)
    assert response.status_code == 202, response.json
    assert events == ["documents", "prepare", "thread"]
    binding_path = artifacts / "proc" / "input.json"
    published = binding_path.read_bytes()
    published_stat = binding_path.stat()
    assert json.loads(published) == binding
    config_path = artifacts / "proc" / "proc_data_config.yaml"
    persisted_config = config_path.read_bytes()
    cache_path = artifacts / "proc" / "cache.json"
    cache_path.write_text('{"synthetic": true}\n', encoding="utf-8")

    reloaded_app = new_app()
    first_context = first_app.extensions["concept_graphs_context"]
    reloaded_context = reloaded_app.extensions["concept_graphs_context"]
    assert reloaded_context is not first_context
    assert reloaded_context.pipeline.active_objects == {}
    assert reloaded_context.processes.threads == {}
    response = reloaded_app.test_client().get(
        "/pipeline/configuration?default=false&process=proc"
    )
    assert response.status_code == 200, response.json
    assert response.json["input"] == binding
    assert response.json["config"]["data"] == {"marker": "stored-雪"}
    assert response.json["language"] == "en"

    events.clear()
    response = post(reloaded_app, binding)
    assert response.status_code == 202, response.json
    # Identical resume still loads documents; it is not an offline cached resume.
    assert events == ["documents", "prepare", "cache", "thread"]
    assert binding_path.read_bytes() == published
    assert binding_path.stat().st_ino == published_stat.st_ino
    assert binding_path.stat().st_mtime_ns == published_stat.st_mtime_ns

    for rejection in ("dataSourceId", "index", "missing", "invalid"):
        requested = dict(binding)
        if rejection in ("dataSourceId", "index"):
            requested[rejection] = "different"
        elif rejection == "missing":
            binding_path.unlink()
        else:
            binding_path.write_text("{}\n", encoding="utf-8")
        before = binding_path.read_bytes() if binding_path.exists() else None
        events.clear()
        response = post(new_app(), requested)
        assert response.status_code == 409, (rejection, response.json)
        assert response.json["error"]
        assert events == [], rejection  # No fetch, preparation, cache load, or thread.
        assert (binding_path.read_bytes() if binding_path.exists() else None) == before
        assert config_path.read_bytes() == persisted_config
        assert cache_path.read_text(encoding="utf-8") == '{"synthetic": true}\n'


def test_conflict_is_checked_before_pipeline_cache_mutation(monkeypatch, tmp_path):
    import src.api.pipeline as module

    existing = {"kind": "server", "dataSourceId": "s", "index": "old"}
    ensure_server_binding(tmp_path, "proc", existing)
    requested = {"kind": "server", "dataSourceId": "s", "index": "new"}
    request_data = PipelineRequestData(input_binding=requested, vector_store_config=None)
    marker = []
    monkeypatch.setattr(module, "get_pipeline_query_params", lambda *args: _query())
    monkeypatch.setattr(module, "parse_pipeline_request", lambda *args: (request_data, None))
    monkeypatch.setattr(module, "prepare_pipeline_processes", lambda *args: marker.append(True))
    app = Flask(__name__)
    storage = SimpleNamespace(file_storage_dir=tmp_path, upload_storage_dir=tmp_path / "uploads")
    with app.test_request_context("/pipeline", method="POST"):
        response, status = run_complete_pipeline(
            app,
            SimpleNamespace(running={}, threads={}),
            SimpleNamespace(active_objects={}),
            storage,
        )
    assert status == 409
    assert marker == []
    assert response.json["error"]
