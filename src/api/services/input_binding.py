"""Strict validation and durable storage for a pipeline's original input."""

import json
import os
import pathlib
import uuid


class InputBindingError(ValueError):
    """Raised when an input binding is malformed."""


class InputBindingConflictError(ValueError):
    """Raised when a process is already associated with another input."""


def validate_input_binding(value, *, request_kind: str | None = None) -> dict:
    """Return a canonical binding after exact schema validation."""
    if not isinstance(value, dict):
        raise InputBindingError("input must be a JSON object")
    kind = value.get("kind")
    if request_kind == "json" and kind != "server":
        raise InputBindingError("JSON pipeline input kind must be 'server'")
    if kind == "server":
        expected = {"kind", "dataSourceId", "index"}
        if set(value) != expected:
            raise InputBindingError(
                "server input must contain exactly kind, dataSourceId, and index"
            )
        for field in ("dataSourceId", "index"):
            field_value = value[field]
            if not isinstance(field_value, str) or not field_value.strip():
                raise InputBindingError(f"input.{field} must be a nonblank string")
        return {
            "kind": "server",
            "dataSourceId": value["dataSourceId"],
            "index": value["index"],
        }
    if kind == "zip":
        if set(value) != {"kind"}:
            raise InputBindingError("fresh ZIP input must contain exactly kind")
        return {"kind": "zip"}
    raise InputBindingError("input.kind must be 'server' or 'zip'")


def validate_stored_binding(value) -> dict:
    """Validate either canonical durable binding shape."""
    if isinstance(value, dict) and value.get("kind") == "zip":
        if set(value) != {"kind", "uploadId"}:
            raise InputBindingError(
                "stored ZIP input must contain exactly kind and uploadId"
            )
        upload_id = value["uploadId"]
        if not isinstance(upload_id, str) or not upload_id.strip():
            raise InputBindingError("input.uploadId must be a nonblank string")
        return {"kind": "zip", "uploadId": upload_id}
    return validate_input_binding(value)


def _binding_path(artifact_root, process_name: str) -> pathlib.Path:
    return pathlib.Path(artifact_root) / process_name / "input.json"


def _read_binding(path: pathlib.Path) -> dict:
    try:
        with path.open("r", encoding="utf-8") as stream:
            return validate_stored_binding(json.load(stream))
    except (OSError, UnicodeError, json.JSONDecodeError, InputBindingError) as exc:
        raise InputBindingConflictError(
            "Existing pipeline input binding is missing or invalid"
        ) from exc


def read_process_binding(artifact_root, process_name: str) -> dict:
    """Read and validate the durable binding for a stored process."""
    return _read_binding(_binding_path(artifact_root, process_name))


def _has_process_artifacts(process_dir: pathlib.Path) -> bool:
    if not process_dir.exists():
        return False
    return any(
        entry.name != "input.json"
        and not (
            entry.name.startswith(".input.json.") and entry.name.endswith(".tmp")
        )
        for entry in process_dir.iterdir()
    )


def _atomic_create(path: pathlib.Path, binding: dict) -> bool:
    """Publish a complete binding without replacing an existing winner."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="") as stream:
            json.dump(binding, stream, ensure_ascii=False, separators=(",", ":"))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            return False
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        return True
    finally:
        temporary.unlink(missing_ok=True)


def _create_or_compare(path: pathlib.Path, binding: dict) -> None:
    if _atomic_create(path, binding):
        return
    if _read_binding(path) != binding:
        raise InputBindingConflictError(
            "Pipeline input conflicts with its stored input binding"
        )


def ensure_server_binding(artifact_root, process_name: str, binding: dict) -> None:
    """Create a server binding or require exact identity with the existing one."""
    canonical = validate_input_binding(binding)
    if canonical["kind"] != "server":
        raise InputBindingError("A server input binding is required")
    path = _binding_path(artifact_root, process_name)
    if path.exists():
        if _read_binding(path) != canonical:
            raise InputBindingConflictError(
                "Pipeline input conflicts with its stored input binding"
            )
        return
    if _has_process_artifacts(path.parent):
        raise InputBindingConflictError(
            "Existing pipeline artifacts have no valid input binding"
        )
    _create_or_compare(path, canonical)


def preflight_fresh_zip(artifact_root, process_name: str) -> None:
    """Reject a fresh archive for any already-bound or artifact-bearing process."""
    path = _binding_path(artifact_root, process_name)
    if path.exists() or _has_process_artifacts(path.parent):
        raise InputBindingConflictError(
            "A fresh ZIP cannot reuse an existing pipeline process"
        )


def persist_zip_binding(artifact_root, process_name: str, upload_id: str) -> dict:
    """Persist the server-generated upload identity after atomic ZIP publication."""
    if not isinstance(upload_id, str) or not upload_id.strip():
        raise InputBindingError("Published ZIP did not produce a valid uploadId")
    path = _binding_path(artifact_root, process_name)
    if _has_process_artifacts(path.parent):
        raise InputBindingConflictError(
            "Existing pipeline artifacts prevent ZIP input binding creation"
        )
    binding = {"kind": "zip", "uploadId": upload_id}
    _create_or_compare(path, binding)
    return binding
