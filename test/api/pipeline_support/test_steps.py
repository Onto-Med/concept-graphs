import zipfile
from types import SimpleNamespace

import pytest
from flask import Flask

from src.api.pipeline_support.models import PipelineRequestData
from src.api.pipeline_support.steps import (
    UploadConflictError,
    configure_process_step,
    embedding_storage_method,
    pipeline_process_definitions,
    prepare_pipeline_processes,
)
from src.api.services.upload_storage import UploadLimits, UploadValidationError
from src.pipeline.status import PipelineQueryParams, ProcessStatus, StepsName
from src.pipeline.steps.preprocessing_util import PreprocessingUtil


class FakeProcessor:
    existing_steps = set()
    deleted = []
    configured = []

    def __init__(self, app, file_storage):
        self.app = app
        self.file_storage = file_storage
        self.storage_method = "vectorstore"
        self.config = {}
        self.process_name = None

    def has_process(self, process_name):
        return self.step_name in self.existing_steps

    def delete_process(self, process_name):
        self.deleted.append((self.step_name, process_name))

    def read_labels(self, labels):
        self.labels = labels

    def read_data(self, data, replace_keys=None, label_getter=None):
        self.data = data
        self.replace_keys = replace_keys
        self.label_getter = label_getter


class FakeDataProcessor(FakeProcessor):
    step_name = StepsName.DATA


class FakeEmbeddingProcessor(FakeProcessor):
    step_name = StepsName.EMBEDDING


class FakeClusteringProcessor(FakeProcessor):
    step_name = StepsName.CLUSTERING


class FakeGraphProcessor(FakeProcessor):
    step_name = StepsName.GRAPH


class FakeIntegrationProcessor(FakeProcessor):
    step_name = StepsName.INTEGRATION


def _query_params(
    skip_present=True,
    omitted_pipeline_steps=None,
    process_name="proc",
):
    return PipelineQueryParams(
        process_name=process_name,
        language="en",
        skip_present=skip_present,
        omitted_pipeline_steps=omitted_pipeline_steps or [],
        return_statistics=False,
    )


def _app_context(tmp_path):
    return SimpleNamespace(
        app=SimpleNamespace(
            config={}, logger=SimpleNamespace(info=lambda *args, **kwargs: None)
        ),
        storage=SimpleNamespace(
            file_storage_dir=tmp_path / "artifacts",
            upload_storage_dir=tmp_path / "durable-uploads",
        ),
        pipeline=SimpleNamespace(active_objects={}),
        processes=SimpleNamespace(running={}),
    )


def _patch_processors(monkeypatch):
    import src.api.pipeline_support.steps as steps

    monkeypatch.setattr(steps, "PreprocessingUtil", FakeDataProcessor)
    monkeypatch.setattr(steps, "PhraseEmbeddingUtil", FakeEmbeddingProcessor)
    monkeypatch.setattr(steps, "ClusteringUtil", FakeClusteringProcessor)
    monkeypatch.setattr(steps, "GraphCreationUtil", FakeGraphProcessor)
    monkeypatch.setattr(steps, "ConceptGraphIntegrationUtil", FakeIntegrationProcessor)
    monkeypatch.setattr(
        steps,
        "read_config",
        lambda app, processor, process_type, process_name, config, language, mode, persist=True: (
            setattr(processor, "process_name", process_name)
        ),
    )
    monkeypatch.setattr(steps, "persist_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        steps,
        "load_skipped_step",
        lambda app_context, query_params, step_name, vector_store_config: (
            app_context.pipeline.active_objects[query_params.process_name].update(
                {step_name: f"loaded-{step_name}"}
            )
        ),
    )


def test_pipeline_process_definitions_adds_integration_only_with_vector_store():
    request_data = PipelineRequestData()

    without_vectorstore = pipeline_process_definitions(None, request_data)
    with_vectorstore = pipeline_process_definitions(
        {"url": "http://vector"}, request_data
    )

    assert [step for step, *_ in without_vectorstore] == [
        StepsName.DATA,
        StepsName.EMBEDDING,
        StepsName.CLUSTERING,
        StepsName.GRAPH,
    ]
    assert [step for step, *_ in with_vectorstore] == [
        StepsName.DATA,
        StepsName.EMBEDDING,
        StepsName.CLUSTERING,
        StepsName.GRAPH,
        StepsName.INTEGRATION,
    ]


def test_embedding_storage_method_selects_vectorstore_only_when_configured():
    processor = SimpleNamespace(storage_method="vectorstore")

    assert embedding_storage_method(processor, None) == ("pickle", None)
    assert embedding_storage_method(processor, {"url": "http://vector"}) == (
        "vectorstore",
        {"url": "http://vector"},
    )

    processor.storage_method = "pickle"
    assert embedding_storage_method(processor, {"url": "http://vector"}) == (
        "pickle",
        None,
    )


def test_data_step_uses_operator_limits_not_request_config(monkeypatch, tmp_path):
    _patch_processors(monkeypatch)
    FakeProcessor.existing_steps = set()
    app_context = _app_context(tmp_path)
    app_context.app.config = {
        "ZIP_MAX_ARCHIVE_BYTES": 123,
        "ZIP_MAX_ENTRY_BYTES": 10,
        "ZIP_MAX_TOTAL_UNCOMPRESSED_BYTES": 20,
    }

    prepared = prepare_pipeline_processes(
        app_context,
        _query_params(skip_present=False),
        PipelineRequestData(
            data="data",
            data_config={"max_archive_bytes": 999999},
        ),
        vector_store_config=None,
    )

    data_process = prepared.processes_threading[0][0]
    assert data_process.upload_limits == UploadLimits(
        max_archive_bytes=123,
        max_entry_bytes=10,
        max_total_uncompressed_bytes=20,
    )


def test_unsupported_zip_fails_before_binding_or_config_publication(tmp_path):
    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    durable_root = tmp_path / "durable"
    archive_path = tmp_path / "unsupported.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("report.bin", b"data")

    app = Flask(__name__)
    app_context = SimpleNamespace(
        app=app,
        storage=SimpleNamespace(
            file_storage_dir=artifact_root,
            upload_storage_dir=durable_root,
        ),
    )
    processor = PreprocessingUtil(app=app, file_storage=artifact_root)
    request_data = PipelineRequestData(
        data=archive_path,
        data_upload=True,
        input_binding={"kind": "zip"},
        data_config={},
    )

    with pytest.raises(UploadValidationError, match="no supported document members"):
        configure_process_step(
            app_context,
            processor,
            StepsName.DATA,
            request_data.data_config,
            _query_params(skip_present=False),
            request_data,
            None,
        )

    process_dir = artifact_root / "proc"
    assert process_dir.is_dir()
    assert list(process_dir.iterdir()) == []
    published = durable_root / "published"
    assert not published.exists() or list(published.iterdir()) == []


def test_prepare_pipeline_processes_copies_generated_upload_references(
    monkeypatch, tmp_path
):
    _patch_processors(monkeypatch)
    binding_was_published = []

    def assert_binding_precedes_config(*args, **kwargs):
        binding_was_published.append(
            (tmp_path / "artifacts" / "proc" / "input.json").exists()
        )

    import src.api.pipeline_support.steps as steps

    monkeypatch.setattr(steps, "persist_config", assert_binding_precedes_config)
    FakeProcessor.existing_steps = set()
    references = [
        {"uploadId": "upload", "documentId": "one"},
        {"uploadId": "upload", "documentId": "two"},
    ]

    prepared = prepare_pipeline_processes(
        _app_context(tmp_path),
        _query_params(skip_present=False),
        PipelineRequestData(
            data=[{"uploadReference": reference} for reference in references],
            data_upload=True,
        ),
        vector_store_config=None,
    )

    assert prepared.upload_references == references
    assert prepared.upload_references[0] is not references[0]
    assert binding_was_published == [True]
    assert (
        tmp_path / "artifacts" / "proc" / "input.json"
    ).read_text(encoding="utf-8") == '{"kind":"zip","uploadId":"upload"}\n'


def test_prepare_pipeline_processes_skips_and_loads_present_steps(
    monkeypatch, tmp_path
):
    _patch_processors(monkeypatch)
    FakeProcessor.existing_steps = {StepsName.DATA, StepsName.EMBEDDING}
    app_context = _app_context(tmp_path)

    prepared = prepare_pipeline_processes(
        app_context,
        _query_params(skip_present=True),
        PipelineRequestData(data="data"),
        vector_store_config=None,
    )

    assert [step for _, _, step in prepared.processes_threading] == [
        StepsName.CLUSTERING,
        StepsName.GRAPH,
    ]
    assert app_context.pipeline.active_objects["proc"][StepsName.DATA] == "loaded-data"
    assert app_context.pipeline.active_objects["proc"][StepsName.EMBEDDING] == (
        "loaded-embedding"
    )
    statuses = app_context.processes.running["proc"]["status"]
    finished_steps = [
        status["name"]
        for status in statuses
        if status["status"] == ProcessStatus.FINISHED
    ]
    assert finished_steps == [StepsName.DATA, StepsName.EMBEDDING]


def test_prepare_pipeline_processes_omitted_step_is_not_scheduled(
    monkeypatch, tmp_path
):
    _patch_processors(monkeypatch)
    FakeProcessor.existing_steps = set()
    app_context = _app_context(tmp_path)

    prepared = prepare_pipeline_processes(
        app_context,
        _query_params(omitted_pipeline_steps=[StepsName.INTEGRATION]),
        PipelineRequestData(),
        vector_store_config={"url": "http://vector"},
    )

    assert StepsName.INTEGRATION not in [
        step for _, _, step in prepared.processes_threading
    ]
    integration_status = next(
        status
        for status in app_context.processes.running["proc"]["status"]
        if status["name"] == StepsName.INTEGRATION
    )
    assert integration_status["status"] == ProcessStatus.FINISHED


def test_new_upload_conflicts_instead_of_skipping_existing_preprocessing(
    monkeypatch, tmp_path
):
    import pytest

    _patch_processors(monkeypatch)
    FakeProcessor.existing_steps = {StepsName.DATA}
    app_context = _app_context(tmp_path)
    existing_cache = {StepsName.DATA: "existing-data"}
    app_context.pipeline.active_objects["proc"] = existing_cache
    existing_status = {"status": [{"name": "existing", "status": "finished"}]}
    app_context.processes.running["proc"] = existing_status
    staged = tmp_path / "staged.zip"
    staged.write_bytes(b"zip")

    with pytest.raises(UploadConflictError, match="cannot be submitted"):
        prepare_pipeline_processes(
            app_context,
            _query_params(skip_present=True),
            PipelineRequestData(data=staged, data_upload=True),
            vector_store_config=None,
        )

    assert app_context.pipeline.active_objects["proc"] is existing_cache
    assert app_context.pipeline.active_objects["proc"] == {
        StepsName.DATA: "existing-data"
    }
    assert app_context.processes.running["proc"] is existing_status
    assert app_context.processes.running["proc"] == {
        "status": [{"name": "existing", "status": "finished"}]
    }


def test_prepare_pipeline_processes_deletes_existing_step_when_not_skipping(
    monkeypatch, tmp_path
):
    _patch_processors(monkeypatch)
    FakeProcessor.existing_steps = {StepsName.DATA}
    FakeProcessor.deleted = []
    app_context = _app_context(tmp_path)

    prepared = prepare_pipeline_processes(
        app_context,
        _query_params(skip_present=False),
        PipelineRequestData(data="data"),
        vector_store_config=None,
    )

    assert FakeProcessor.deleted == [(StepsName.DATA, "proc")]
    assert [step for _, _, step in prepared.processes_threading] == [
        StepsName.DATA,
        StepsName.EMBEDDING,
        StepsName.CLUSTERING,
        StepsName.GRAPH,
    ]
