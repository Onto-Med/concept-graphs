"""Request parsing and temporary upload handling for the pipeline route."""

import json
import pathlib
import uuid

import yaml
from flask import jsonify, request
from werkzeug.datastructures import FileStorage

from src.api.pipeline_support.models import DEFAULT_VECTOR_STORE, PipelineRequestData
from src.api.request_parsing import pipeline_json_config
from src.api.responses import HTTPResponses
from src.api.services.input_binding import InputBindingError, validate_input_binding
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


def _error_response(process_name: str, message: str):
    return jsonify(name=process_name, error=message), int(HTTPResponses.BAD_REQUEST)


def _apply_server_binding(document_server, binding: dict) -> dict:
    if not isinstance(document_server, dict):
        raise InputBindingError("document_server must be an object")
    result = document_server.copy()
    for field in ("dataSourceId", "index"):
        if field in result and result[field] != binding[field]:
            raise InputBindingError(
                f"document_server.{field} must exactly match input.{field}"
            )
        result[field] = binding[field]
    return result


def _parse_multipart_input() -> dict:
    parts = request.files.getlist("input")
    if request.form.getlist("input") or len(parts) != 1:
        raise InputBindingError(
            "multipart requests require exactly one input application/json part"
        )
    part = parts[0]
    if not isinstance(part, FileStorage) or part.mimetype != "application/json":
        raise InputBindingError("multipart input part must use application/json")
    try:
        value = json.load(part.stream)
    except (UnicodeError, json.JSONDecodeError, TypeError) as exc:
        raise InputBindingError("multipart input part is not valid JSON") from exc
    finally:
        part.stream.seek(0)
    return validate_input_binding(value)


def parse_json_pipeline_request(
    config_object_json: pipeline_json_config,
    query_params: pipeline_query_params,
):
    """Build pipeline request data from an application/json request body."""
    process_name = (
        config_object_json.name
        if config_object_json.name is not None
        else query_params.process_name
    )
    try:
        binding = validate_input_binding(
            config_object_json.input, request_kind="json"
        )
        if config_object_json.document_server is None:
            raise InputBindingError(
                "Server input requires a document_server configuration"
            )
        document_server = _apply_server_binding(
            config_object_json.document_server, binding
        )
    except InputBindingError as exc:
        return None, _error_response(process_name, str(exc))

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
            input_binding=binding,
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
    forbidden_fields = set(
        FORBIDDEN_OWNERSHIP_FIELDS.intersection(
            set(request.form).union(request.files)
        )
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

    try:
        binding = _parse_multipart_input()
    except InputBindingError as exc:
        return None, _error_response(query_params.process_name, str(exc))

    data_parts = request.files.getlist("data")
    document_server_parts = request.files.getlist("document_server_config")
    if len(data_parts) > 1 or len(document_server_parts) > 1:
        return None, _error_response(
            query_params.process_name, "Duplicate data or document_server_config parts"
        )
    data = data_parts[0] if data_parts else False
    document_server_config = (
        document_server_parts[0] if document_server_parts else False
    )
    vector_store_config = request.files.get("vectorstore_server_config", False)
    data_upload = False

    try:
        if binding["kind"] == "server":
            if data:
                raise InputBindingError("Server input forbids a data upload")
            if not document_server_config:
                raise InputBindingError(
                    "Server input requires document_server_config"
                )
            parsed_document_server = yaml.safe_load(document_server_config.stream)
            document_server_config.stream.seek(0)
            document_server_config = _apply_server_binding(
                parsed_document_server, binding
            )
        else:
            if not data:
                raise InputBindingError("Fresh ZIP input requires data")
            if (
                document_server_config
                or "dataSourceId" in request.form
                or "dataSourceId" in request.files
            ):
                raise InputBindingError(
                    "ZIP input forbids document_server_config and dataSourceId"
                )
    except (InputBindingError, yaml.YAMLError) as exc:
        return None, _error_response(query_params.process_name, str(exc))

    if vector_store_config:
        if isinstance(vector_store_config, FileStorage):
            vector_store_config = yaml.safe_load(vector_store_config.stream)
        else:
            vector_store_config = DEFAULT_VECTOR_STORE.copy()
    else:
        vector_store_config = DEFAULT_VECTOR_STORE.copy()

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
        if binding["kind"] == "zip":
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
            input_binding=binding,
        ),
        None,
    )


def parse_pipeline_request(app_context, query_params, config_object_json):
    """Dispatch request parsing based on the incoming content type."""
    content_type_json = request.headers.get("Content-Type") == "application/json"
    if content_type_json:
        return parse_json_pipeline_request(config_object_json, query_params)
    return parse_multipart_pipeline_request(app_context, query_params)
