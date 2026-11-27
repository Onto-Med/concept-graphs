"""Request parsing and temporary upload handling for the pipeline route."""

import pathlib
import uuid

import yaml
from flask import jsonify, request
from werkzeug.datastructures import FileStorage

from src.api.pipeline_support.models import DEFAULT_VECTOR_STORE, PipelineRequestData
from src.api.request_parsing import pipeline_json_config
from src.api.responses import HTTPResponses
from src.api.services.upload_storage import UploadLimits
from src.pipeline.status import StepsName, pipeline_query_params


FORBIDDEN_OWNERSHIP_FIELDS = frozenset(
    {"owningService", "ownershipContext", "callerIdentity"}
)
MULTIPART_CONFIG_FIELDS = (
    "document_server_config",
    "vectorstore_server_config",
    f"{StepsName.DATA}_config",
    f"{StepsName.EMBEDDING}_config",
    f"{StepsName.CLUSTERING}_config",
    f"{StepsName.GRAPH}_config",
)


def find_forbidden_ownership_fields(value) -> set[str]:
    """Return forbidden ownership keys found anywhere in request JSON."""
    if isinstance(value, dict):
        found = FORBIDDEN_OWNERSHIP_FIELDS.intersection(value)
        for nested in value.values():
            found = found.union(find_forbidden_ownership_fields(nested))
        return found
    if isinstance(value, list):
        found = set()
        for nested in value:
            found.update(find_forbidden_ownership_fields(nested))
        return found
    return set()


def find_forbidden_multipart_config_fields() -> set[str]:
    """Parse only multipart configuration files and find forbidden keys."""
    found = set()
    for field_name in MULTIPART_CONFIG_FIELDS:
        config_file = request.files.get(field_name)
        if not isinstance(config_file, FileStorage):
            continue
        try:
            parsed_config = yaml.safe_load(config_file.stream)
        finally:
            config_file.stream.seek(0)
        found.update(find_forbidden_ownership_fields(parsed_config))
    return found


def temporary_upload_path(
    file_storage_dir: pathlib.Path,
    upload: FileStorage,
    *,
    max_bytes: int,
) -> pathlib.Path:
    """Copy an upload to a unique server path without reading it unboundedly."""
    if not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes <= 0:
        raise ValueError("Upload byte limit must be a positive integer")
    directory = file_storage_dir / ".tmp_streams"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / uuid.uuid4().hex
    written = 0
    try:
        with target.open("xb") as output:
            while chunk := upload.stream.read(min(64 * 1024, max_bytes + 1)):
                written += len(chunk)
                if written > max_bytes:
                    raise ValueError(f"Upload exceeds byte limit ({max_bytes})")
                output.write(chunk)
        return target
    except Exception:
        target.unlink(missing_ok=True)
        raise


def parse_json_pipeline_request(
    config_object_json: pipeline_json_config,
    query_params: pipeline_query_params,
):
    """Build pipeline request data from an application/json request body."""
    document_server = config_object_json.document_server
    if document_server is None:
        return None, (
            jsonify(
                name=(
                    config_object_json.name
                    if config_object_json.name is not None
                    else query_params.process_name
                ),
                error="No configuration entry for documents on a server provided.",
            ),
            int(HTTPResponses.BAD_REQUEST),
        )

    return (
        PipelineRequestData(
            document_server_config=document_server.copy(),
            vector_store_config=(
                config_object_json.vectorstore_server
                if config_object_json.vectorstore_server is not None
                else DEFAULT_VECTOR_STORE.copy()
            ),
            replace_keys=document_server.get("replace_keys", {"text": "content"}),
            label_getter=document_server.get("label_key", None),
            data_config=config_object_json.data,
            embedding_config=config_object_json.embedding,
            clustering_config=config_object_json.clustering,
            graph_config=config_object_json.graph,
            content_type_json=True,
        ),
        None,
    )


def cleanup_staged_request_files(request_data: PipelineRequestData | None) -> None:
    """Remove server-created request staging files, if any."""
    if request_data is None:
        return
    for candidate in (request_data.data, request_data.labels):
        if isinstance(candidate, pathlib.Path):
            candidate.unlink(missing_ok=True)


def parse_multipart_pipeline_request(
    app_context,
    query_params: pipeline_query_params,
):
    """Build pipeline request data from multipart form fields and uploads."""
    forbidden_fields = FORBIDDEN_OWNERSHIP_FIELDS.intersection(
        set(request.form).union(request.files)
    )
    forbidden_fields.update(find_forbidden_multipart_config_fields())
    if forbidden_fields:
        return None, (
            jsonify(
                name=query_params.process_name,
                error=(
                    "ZIP ownership fields are not accepted: "
                    + ", ".join(sorted(forbidden_fields))
                ),
            ),
            int(HTTPResponses.BAD_REQUEST),
        )

    data = request.files.get("data", False)
    document_server_config = request.files.get("document_server_config", False)
    vector_store_config = request.files.get("vectorstore_server_config", False)
    data_upload = False

    if vector_store_config:
        if isinstance(vector_store_config, FileStorage):
            vector_store_config = yaml.safe_load(vector_store_config.stream)
        else:
            vector_store_config = DEFAULT_VECTOR_STORE.copy()
    else:
        vector_store_config = DEFAULT_VECTOR_STORE.copy()

    if not data and not document_server_config:
        return None, (
            jsonify(
                name=query_params.process_name,
                error="Neither data provided for upload with 'data' key nor a config file for documents on a server",
            ),
            int(HTTPResponses.BAD_REQUEST),
        )

    if (
        data
        and not document_server_config
        and StepsName.DATA in query_params.omitted_pipeline_steps
    ):
        return None, (
            jsonify(
                name=query_params.process_name,
                error="A ZIP upload cannot omit the data preprocessing step.",
            ),
            int(HTTPResponses.BAD_REQUEST),
        )

    try:
        limits = UploadLimits.from_config(app_context.app.config)
        if data and not document_server_config:
            data = temporary_upload_path(
                app_context.storage.file_storage_dir,
                data,
                max_bytes=limits.max_archive_bytes,
            )
            data_upload = True

        labels = request.files.get("labels", None)
        if labels is not None:
            labels = temporary_upload_path(
                app_context.storage.file_storage_dir,
                labels,
                max_bytes=limits.max_archive_bytes,
            )
    except (OSError, ValueError) as exc:
        if isinstance(data, pathlib.Path):
            data.unlink(missing_ok=True)
        return None, (
            jsonify(name=query_params.process_name, error=str(exc)),
            int(HTTPResponses.BAD_REQUEST),
        )

    return (
        PipelineRequestData(
            data=data,
            data_upload=data_upload,
            document_server_config=document_server_config,
            vector_store_config=vector_store_config,
            labels=labels,
            data_config=request.files.get(f"{StepsName.DATA}_config", None),
            embedding_config=request.files.get(f"{StepsName.EMBEDDING}_config", None),
            clustering_config=request.files.get(f"{StepsName.CLUSTERING}_config", None),
            graph_config=request.files.get(f"{StepsName.GRAPH}_config", None),
        ),
        None,
    )


def parse_pipeline_request(app_context, query_params, config_object_json):
    """Dispatch request parsing based on the incoming content type."""
    content_type_json = request.headers.get("Content-Type") == "application/json"
    if content_type_json:
        return parse_json_pipeline_request(config_object_json, query_params)
    return parse_multipart_pipeline_request(app_context, query_params)
