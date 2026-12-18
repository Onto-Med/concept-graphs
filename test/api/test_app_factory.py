from pathlib import Path

import pytest

from main import create_app, create_app_context
from src.api.context import AppContext
from src.api.services.upload_storage import UploadLimits, UploadValidationError

EXPECTED_ROUTES = {
    "/",
    "/openapi",
    "/pipeline",
    "/pipeline/configuration",
    "/processes",
    "/status",
    "/status/document-server",
    "/status/rag",
    "/rag/init",
    "/rag/question",
    "/graph/document/<path_arg>",
    "/graph/document/add/status",
    "/preprocessing/<path_arg>",
    "/embedding/<path_arg>",
    "/clustering/<path_arg>",
    "/graph/<path_arg>",
    "/processes/<process_id>/delete",
    "/processes/<process_id>/stop",
}


def test_create_app_registers_context_and_expected_routes(tmp_path):
    app = create_app(file_storage_dir=str(tmp_path), logging_setup_tuples=[])

    assert "concept_graphs_context" in app.extensions
    assert isinstance(app.extensions["concept_graphs_context"], AppContext)
    assert EXPECTED_ROUTES.issubset({rule.rule for rule in app.url_map.iter_rules()})


def test_create_app_context_initializes_grouped_state_and_storage(tmp_path):
    app = create_app(file_storage_dir=str(tmp_path), logging_setup_tuples=[])
    context = app.extensions["concept_graphs_context"]

    assert context.app is app
    assert context.processes.running == {}
    assert context.processes.threads == {}
    assert context.pipeline.active_objects == {}
    assert context.rag.active_by_process == {}
    assert context.storage.file_storage_dir == Path(tmp_path)
    assert context.storage.file_storage_dir.exists()
    assert context.storage.upload_storage_dir == Path("uploads")
    assert context.storage.upload_storage_dir.resolve().is_relative_to(
        context.storage.file_storage_dir.resolve()
    ) is False


def test_app_context_compatibility_aliases(tmp_path):
    app = create_app(file_storage_dir=str(tmp_path), logging_setup_tuples=[])
    context = app.extensions["concept_graphs_context"]

    assert context.running_processes is context.processes.running
    assert context.pipeline_threads_store is context.processes.threads
    assert context.current_active_pipeline_objects is context.pipeline.active_objects
    assert context.file_storage_dir is context.storage.file_storage_dir
    assert context.active_rag is None


def test_create_app_context_can_be_used_directly(tmp_path):
    app = create_app(
        file_storage_dir=str(tmp_path / "app"),
        upload_storage_dir=str(tmp_path / "uploads"),
        logging_setup_tuples=[],
    )
    direct_context = create_app_context(
        app,
        file_storage_dir=str(tmp_path / "direct"),
        upload_storage_dir=str(tmp_path / "durable"),
    )

    assert direct_context.storage.file_storage_dir == tmp_path / "direct"
    assert direct_context.storage.upload_storage_dir == tmp_path / "durable"
    assert direct_context.storage.file_storage_dir.exists()
    assert direct_context.storage.upload_storage_dir.exists()


def test_create_app_normalizes_operator_zip_limits(monkeypatch, tmp_path):
    monkeypatch.setenv("ZIP_MAX_ARCHIVE_BYTES", "101")
    app = create_app(
        file_storage_dir=str(tmp_path / "artifacts"),
        upload_storage_dir=str(tmp_path / "uploads"),
        logging_setup_tuples=[],
        app_config={"ZIP_MAX_ARCHIVE_BYTES": "102"},
    )

    assert app.config["ZIP_MAX_ARCHIVE_BYTES"] == 102
    assert {
        key: app.config[key] for key in UploadLimits.CONFIG_KEYS.values()
    } == UploadLimits(max_archive_bytes=102).as_config()


@pytest.mark.parametrize(
    "app_config",
    [
        {"ZIP_MAX_ENTRIES": "invalid"},
        {"ZIP_MAX_ENTRY_BYTES": 20, "ZIP_MAX_TOTAL_UNCOMPRESSED_BYTES": 10},
    ],
)
def test_create_app_rejects_invalid_operator_zip_limits(tmp_path, app_config):
    with pytest.raises(UploadValidationError):
        create_app(
            file_storage_dir=str(tmp_path / "artifacts"),
            upload_storage_dir=str(tmp_path / "uploads"),
            logging_setup_tuples=[],
            app_config=app_config,
        )


def test_create_app_rejects_upload_root_inside_artifact_root(tmp_path):
    with pytest.raises(ValueError, match="must not be inside"):
        create_app(
            file_storage_dir=str(tmp_path),
            upload_storage_dir=str(tmp_path / "uploads"),
            logging_setup_tuples=[],
        )
