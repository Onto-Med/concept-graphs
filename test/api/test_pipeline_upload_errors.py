from types import SimpleNamespace

import pytest
from flask import Flask

from src.api.pipeline import run_complete_pipeline
from src.api.pipeline_support.models import PipelineRequestData
from src.api.pipeline_support.steps import UploadConflictError
from src.api.services.upload_storage import UploadValidationError
from src.pipeline.status import PipelineQueryParams


@pytest.mark.parametrize(
    ("failure", "expected_status"),
    [
        (UploadValidationError("invalid ZIP"), 400),
        (UploadConflictError("existing preprocessing conflict"), 409),
    ],
)
def test_pipeline_maps_upload_failures_and_cleans_staging(
    monkeypatch, tmp_path, failure, expected_status
):
    import src.api.pipeline as pipeline_module

    staged_data = tmp_path / "staged.zip"
    staged_labels = tmp_path / "labels.yaml"
    staged_data.write_bytes(b"zip")
    staged_labels.write_text("doc: label\n", encoding="utf-8")
    request_data = PipelineRequestData(
        data=staged_data,
        labels=staged_labels,
        data_upload=True,
        vector_store_config=None,
        input_binding={"kind": "zip"},
    )
    query_params = PipelineQueryParams(
        process_name="proc",
        language="en",
        skip_present=True,
        omitted_pipeline_steps=[],
        return_statistics=False,
    )
    monkeypatch.setattr(
        pipeline_module, "get_pipeline_query_params", lambda *args: query_params
    )
    monkeypatch.setattr(
        pipeline_module,
        "parse_pipeline_request",
        lambda *args: (request_data, None),
    )

    def fail_preparation(*args):
        raise failure

    monkeypatch.setattr(
        pipeline_module,
        "prepare_pipeline_processes",
        fail_preparation,
    )

    app = Flask(__name__)
    storage = SimpleNamespace(
        file_storage_dir=tmp_path / "artifacts",
        upload_storage_dir=tmp_path / "durable",
    )
    with app.test_request_context("/pipeline", method="POST"):
        response, status = run_complete_pipeline(
            app,
            SimpleNamespace(running={}, threads={}),
            SimpleNamespace(active_objects={}),
            storage,
        )

    assert status == expected_status
    assert response.json["error"] == str(failure)
    assert not staged_data.exists()
    assert not staged_labels.exists()
