"""Small atomic completion record; never stores document content or credentials."""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from src.api.services.input_binding import read_process_binding
from src.rag.provenance import FORMAT


SPLITTER_CONFIG = {
    "chunk_size": 400, "chunk_overlap": 100,
    "doc_metadata_key": "doc_id", "keep_metadata": ["doc_id", "doc_name", "reference", "upload_reference", "doc_index"],
}


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def store_identity(endpoint: str, index: str, requested: dict, actual: dict) -> str:
    """Hash settings and endpoint, excluding authentication and URL credentials."""
    def public(value):
        if isinstance(value, dict):
            return {
                k: public(v) for k, v in value.items()
                if not any(word in k.lower() for word in (
                    "auth", "password", "secret", "token", "credential", "apikey", "api_key", "headers",
                ))
            }
        if isinstance(value, list):
            return [public(v) for v in value]
        return value

    url = urlsplit(endpoint)
    location = [url.scheme, url.hostname, url.port, url.path.rstrip("/")]
    return _digest([location, index, public(requested), public(actual)])


def marker_path(storage, process: str) -> Path:
    return Path(storage.file_storage_dir, process, "rag-index-state.json")


def write_marker(path: Path, state: str, identity=None, expected_count=None) -> None:
    """Replace atomically; a failed write cannot truncate an earlier record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as out:
            temporary = Path(out.name)
            json.dump({"version": 2, "format": FORMAT, "state": state, "identity": identity,
                       "expected_count": expected_count}, out)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class IndexState:
    """A snapshot bound to store/settings, DATA artifact stats, and splitter config."""

    def __init__(self, storage, process: str, store, splitter=None):
        self.path = marker_path(storage, process)
        self.expected_count = None
        self.storage, self.process, self.store = storage, process, store
        self.splitter = dict(SPLITTER_CONFIG if splitter is None else splitter)
        binding_path = self.path.parent / "input.json"
        self.binding = read_process_binding(storage.file_storage_dir, process) if binding_path.exists() else None
        artifacts = []
        for suffix in ("pickle", "spacy"):
            path = self.path.parent / f"{process}_data.{suffix}"
            stat = path.stat()  # No artifact deserialization or content read.
            artifacts.append([suffix, stat.st_size, stat.st_mtime_ns])
        self.identity = _digest([FORMAT, store.completion_identity(), artifacts, self.splitter, self.binding])

    def write(self, state: str, expected_count=None) -> None:
        write_marker(self.path, state, self.identity, expected_count)
        self.expected_count = expected_count

    def matches_complete(self, count: int) -> bool:
        try:
            self.store.validate_contract()
            if self.path.stat().st_size > 4096:
                return False
            marker = json.loads(self.path.read_text(encoding="utf-8"))
            expected = marker.get("expected_count")
            return (
                marker.get("version") == 2 and marker.get("format") == FORMAT
                and marker.get("state") == "complete"
                and marker.get("identity") == self.identity
                and type(expected) is int and expected > 0 and type(count) is int and expected == count
            )
        except (OSError, ValueError, AttributeError):
            return False

    def unchanged(self) -> bool:
        return self.identity == IndexState(
            self.storage, self.process, self.store, self.splitter,
        ).identity
