from io import BytesIO
from types import SimpleNamespace

import pytest
from flask import Flask
from werkzeug.datastructures import FileStorage

from main import create_app
from src.api.pipeline_support.models import DEFAULT_VECTOR_STORE
from src.api.pipeline_support.request_data import (
    parse_json_pipeline_request,
    parse_multipart_pipeline_request,
    temporary_upload_path,
)
from src.api.request_parsing import (
    parse_document_adding_json,
    parse_pipeline_config_json,
    parse_rag_config_json,
)
from src.api.services.configuration import read_exclusion_ids
from src.pipeline.status import PipelineQueryParams
from src.pipeline.steps.preprocessing_util import PreprocessingUtil


def _input_part(value=None):
    value = value or {"kind": "zip"}
    import json

    return (BytesIO(json.dumps(value).encode()), "input.json", "application/json")


def _query_params(process_name="proc"):
    return PipelineQueryParams(
        process_name=process_name,
        language="en",
        skip_present=True,
        omitted_pipeline_steps=[],
        return_statistics=False,
    )


def test_parse_pipeline_config_json_accepts_vectorstore_aliases():
    parsed = parse_pipeline_config_json(
        {
            "name": "My Corpus",
            "language": "de",
            "document_server": {"replace_keys": {"text": "body"}},
            "vector_store_server": {"url": "http://vector", "port": 1234},
            "config": {
                "data": {"spacy_model": "model"},
                "embedding": {"model": "embedding"},
                "clustering": {"algorithm": "kmeans"},
                "graph": {"restrict_to_cluster": True},
            },
        }
    )

    assert parsed.name == "my_corpus"
    assert parsed.language == "de"
    assert parsed.vectorstore_server == {"url": "http://vector", "port": 1234}
    assert parsed.data.spacy_model == "model"
    assert parsed.graph.restrict_to_cluster is True


def test_parse_json_pipeline_request_requires_document_server():
    parsed_config = parse_pipeline_config_json(
        {
            "name": "proc",
            "input": {"kind": "server", "dataSourceId": "source", "index": "idx"},
            "config": {},
        }
    )

    with Flask(__name__).app_context():
        request_data, error = parse_json_pipeline_request(
            parsed_config, _query_params("proc")
        )

    assert request_data is None
    response, status = error
    assert status == 400
    assert response.json["name"] == "proc"
    assert "requires a document_server" in response.json["error"]


def test_parse_json_pipeline_request_uses_defaults_and_config_sections():
    parsed_config = parse_pipeline_config_json(
        {
            "name": "proc",
            "input": {"kind": "server", "dataSourceId": "source", "index": "idx"},
            "document_server": {
                "url": "http://docs",
                "replace_keys": {"text": "content"},
                "label_key": "label",
            },
            "config": {
                "data": {"n_process": 1},
                "embedding": {"model": "m"},
                "clustering": {"algorithm": "kmeans"},
                "graph": {"restrict_to_cluster": False},
            },
        }
    )

    request_data, error = parse_json_pipeline_request(parsed_config, _query_params())

    assert error is None
    assert request_data.document_server_config["url"] == "http://docs"
    assert request_data.vector_store_config == DEFAULT_VECTOR_STORE
    assert request_data.replace_keys == {"text": "content"}
    assert request_data.label_getter == "label"
    assert request_data.content_type_json is True
    assert request_data.data_config.n_process == 1


def test_parse_multipart_pipeline_request_rejects_missing_data_and_document_server(
    tmp_path,
):
    app = Flask(__name__)
    app_context = SimpleNamespace(storage=SimpleNamespace(file_storage_dir=tmp_path))

    with app.test_request_context(
        "/pipeline", method="POST", data={"input": _input_part()}
    ):
        request_data, error = parse_multipart_pipeline_request(
            app_context, _query_params("proc")
        )

    assert request_data is None
    response, status = error
    assert status == 400
    assert response.json["name"] == "proc"
    assert "requires data" in response.json["error"]


def test_parse_multipart_pipeline_request_saves_uploads_and_reads_vector_config(
    tmp_path,
):
    app = Flask(__name__)
    app_context = SimpleNamespace(
        app=app, storage=SimpleNamespace(file_storage_dir=tmp_path)
    )

    with app.test_request_context(
        "/pipeline",
        method="POST",
        data={
            "input": _input_part(),
            "data": (BytesIO(b"zip-content"), "docs.zip"),
            "labels": (BytesIO(b"labels"), "labels.yaml"),
            "vectorstore_server_config": (
                BytesIO(b"url: http://vector\nport: 9999\n"),
                "vector.yaml",
            ),
        },
    ):
        request_data, error = parse_multipart_pipeline_request(
            app_context,
            _query_params("proc"),
        )

    assert error is None
    assert request_data.data_upload is True
    assert request_data.data.read_bytes() == b"zip-content"
    assert request_data.labels.read_bytes() == b"labels"
    assert request_data.vector_store_config == {"url": "http://vector", "port": 9999}


@pytest.mark.parametrize(
    "field_name", ["owningService", "ownershipContext", "callerIdentity"]
)
def test_multipart_rejects_ownership_fields_before_staging(tmp_path, field_name):
    app = Flask(__name__)
    app_context = SimpleNamespace(
        app=app, storage=SimpleNamespace(file_storage_dir=tmp_path)
    )

    with app.test_request_context(
        "/pipeline",
        method="POST",
        data={
            "data": (BytesIO(b"zip-content"), "docs.zip"),
            field_name: "client-value",
        },
    ):
        request_data, error = parse_multipart_pipeline_request(
            app_context, _query_params("proc")
        )

    assert request_data is None
    response, status = error
    assert status == 400
    assert field_name in response.json["error"]
    assert not (tmp_path / ".tmp_streams").exists()


def test_multipart_rejects_ownership_file_field_before_staging(tmp_path):
    app = Flask(__name__)
    app_context = SimpleNamespace(
        app=app, storage=SimpleNamespace(file_storage_dir=tmp_path)
    )

    with app.test_request_context(
        "/pipeline",
        method="POST",
        data={
            "data": (BytesIO(b"zip-content"), "docs.zip"),
            "ownershipContext": (BytesIO(b"client"), "owner.json"),
        },
    ):
        request_data, error = parse_multipart_pipeline_request(
            app_context, _query_params("proc")
        )

    assert request_data is None
    response, status = error
    assert status == 400
    assert "ownershipContext" in response.json["error"]
    assert not (tmp_path / ".tmp_streams").exists()


@pytest.mark.parametrize(
    "config_field",
    [
        "document_server_config",
        "vectorstore_server_config",
        "data_config",
        "embedding_config",
        "clustering_config",
        "graph_config",
    ],
)
def test_multipart_rejects_nested_ownership_in_configuration_files(
    tmp_path, config_field
):
    app = Flask(__name__)
    app_context = SimpleNamespace(
        app=app, storage=SimpleNamespace(file_storage_dir=tmp_path)
    )

    with app.test_request_context(
        "/pipeline",
        method="POST",
        data={
            "data": (BytesIO(b"zip-content"), "docs.zip"),
            config_field: (
                BytesIO(b"nested:\n  values:\n    - callerIdentity: client\n"),
                "config.yaml",
            ),
        },
    ):
        request_data, error = parse_multipart_pipeline_request(
            app_context, _query_params("proc")
        )

    assert request_data is None
    response, status = error
    assert status == 400
    assert "callerIdentity" in response.json["error"]
    assert not (tmp_path / ".tmp_streams").exists()


@pytest.mark.parametrize(
    "payload",
    [
        {"owningService": "client", "config": {}},
        {"config": {"data": {"ownershipContext": {"owner": "client"}}}},
        {"config": {"callerIdentity": "client"}},
    ],
)
def test_json_pipeline_rejects_ownership_fields(tmp_path, payload):
    app = create_app(
        file_storage_dir=str(tmp_path / "artifacts"),
        upload_storage_dir=str(tmp_path / "durable"),
        logging_setup_tuples=[],
    )

    response = app.test_client().post("/pipeline", json=payload)

    assert response.status_code == 400
    assert "ownership fields are not accepted" in response.json["error"]
    assert not (tmp_path / "artifacts" / ".tmp_streams").exists()


def test_zip_request_cannot_omit_data_step(tmp_path):
    artifact_root = tmp_path / "artifacts"
    durable_root = tmp_path / "durable"
    app = create_app(
        file_storage_dir=str(artifact_root),
        upload_storage_dir=str(durable_root),
        logging_setup_tuples=[],
    )

    response = app.test_client().post(
        "/pipeline?process=proc&skip_steps=data",
        data={
            "input": _input_part(),
            "data": (BytesIO(b"zip-content"), "docs.zip"),
        },
    )

    assert response.status_code == 400
    assert "cannot omit" in response.json["error"]
    assert "uploadReferences" not in response.json
    assert not (artifact_root / ".tmp_streams").exists()
    published = durable_root / "published"
    assert not published.exists() or list(published.iterdir()) == []


def test_operator_archive_limit_caps_request_staging(tmp_path):
    app = Flask(__name__)
    app.config["ZIP_MAX_ARCHIVE_BYTES"] = 3
    app_context = SimpleNamespace(
        app=app, storage=SimpleNamespace(file_storage_dir=tmp_path)
    )

    with app.test_request_context(
        "/pipeline",
        method="POST",
        data={
            "input": _input_part(),
            "data": (BytesIO(b"four"), "docs.zip"),
        },
    ):
        request_data, error = parse_multipart_pipeline_request(
            app_context,
            _query_params("proc"),
        )

    assert request_data is None
    response, status = error
    assert status == 400
    assert "byte limit (3)" in response.json["error"]
    assert list((tmp_path / ".tmp_streams").iterdir()) == []


def test_label_staging_failure_cleans_already_staged_zip(tmp_path):
    app = Flask(__name__)
    app.config["ZIP_MAX_ARCHIVE_BYTES"] = 3
    app_context = SimpleNamespace(
        app=app, storage=SimpleNamespace(file_storage_dir=tmp_path)
    )

    with app.test_request_context(
        "/pipeline",
        method="POST",
        data={
            "input": _input_part(),
            "data": (BytesIO(b"zip"), "docs.zip"),
            "labels": (BytesIO(b"four"), "labels.yaml"),
        },
    ):
        request_data, error = parse_multipart_pipeline_request(
            app_context,
            _query_params("proc"),
        )

    assert request_data is None
    response, status = error
    assert status == 400
    assert "byte limit (3)" in response.json["error"]
    assert list((tmp_path / ".tmp_streams").iterdir()) == []


def test_preprocessing_config_drops_operator_only_zip_limits(tmp_path):
    app = Flask(__name__)
    processor = PreprocessingUtil(app, str(tmp_path))

    processor.read_config(
        {
            "corpus_name": "caller-value",
            "max_archive_bytes": 999999999,
            "max_entry_bytes": 999999999,
            "max_entries": 999999999,
            "max_total_uncompressed_bytes": 999999999,
            "max_total_decoded_characters": 999999999,
            "ZIP_MAX_ARCHIVE_BYTES": 999999999,
        },
        process_name="proc",
    )

    assert set(processor.config).isdisjoint(
        {
            "max_archive_bytes",
            "max_entry_bytes",
            "max_entries",
            "max_total_uncompressed_bytes",
            "max_total_decoded_characters",
            "ZIP_MAX_ARCHIVE_BYTES",
        }
    )


def test_staged_labels_are_read_and_cleaned(tmp_path):
    app = Flask(__name__)
    labels_path = tmp_path / "labels.yaml"
    labels_path.write_text("report: category\n", encoding="utf-8")
    processor = PreprocessingUtil(app, str(tmp_path))

    processor.read_labels(labels_path)

    assert processor.labels == {"report": "category"}
    assert not labels_path.exists()


def test_temporary_upload_path_is_unique_and_bounded(tmp_path):
    first = temporary_upload_path(
        tmp_path,
        FileStorage(stream=BytesIO(b"one"), filename="same.zip"),
        max_bytes=3,
    )
    second = temporary_upload_path(
        tmp_path,
        FileStorage(stream=BytesIO(b"two"), filename="same.zip"),
        max_bytes=3,
    )

    assert first != second
    assert first.read_bytes() == b"one"
    assert second.read_bytes() == b"two"
    with pytest.raises(ValueError, match="byte limit"):
        temporary_upload_path(
            tmp_path,
            FileStorage(stream=BytesIO(b"toolarge"), filename="same.zip"),
            max_bytes=3,
        )
    assert len(list((tmp_path / ".tmp_streams").iterdir())) == 2


def test_parse_document_adding_json_and_rag_config_aliases():
    document_config = parse_document_adding_json(
        {
            "language": "en",
            "documents": [{"id": "doc-1"}],
            "vectorstore_server": {"url": "http://vector"},
        }
    )
    rag_config = parse_rag_config_json(
        {
            "api_key": "key",
            "language": "de",
            "chatter": {"model": "m"},
            "vector-store_server": {"url": "http://vector"},
            "prompt_template": {},
        }
    )

    assert document_config.documents == [{"id": "doc-1"}]
    assert document_config.vectorstore_server == {"url": "http://vector"}
    assert rag_config.api_key == "key"
    assert rag_config.language == "de"
    assert rag_config.vectorstore_server == {"url": "http://vector"}
    assert rag_config.prompt_template is None


def test_read_exclusion_ids_from_string_and_filestorage():
    assert read_exclusion_ids("[1, 2, 3]") == [1, 2, 3]
    assert read_exclusion_ids("not-a-list") == []
    assert read_exclusion_ids(
        FileStorage(stream=BytesIO(b"4,5"), filename="exclude.txt")
    ) == [4, 5]
