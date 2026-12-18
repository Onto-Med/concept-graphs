"""Durable, immutable storage for ZIP uploads."""

from __future__ import annotations

import codecs
import ctypes
import errno
import json
import logging
import os
import shutil
import sys
import uuid
import zipfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import ClassVar


LOGGER = logging.getLogger(__name__)


class UploadValidationError(ValueError):
    """Raised when an upload cannot be validated and published safely."""


@dataclass(frozen=True)
class UploadLimits:
    """Operator-owned finite ZIP limits (bytes except decoded characters)."""

    CONFIG_KEYS: ClassVar[dict[str, str]] = {
        "max_archive_bytes": "ZIP_MAX_ARCHIVE_BYTES",
        "max_entry_bytes": "ZIP_MAX_ENTRY_BYTES",
        "max_entries": "ZIP_MAX_ENTRIES",
        "max_total_uncompressed_bytes": "ZIP_MAX_TOTAL_UNCOMPRESSED_BYTES",
        "max_total_decoded_characters": "ZIP_MAX_TOTAL_DECODED_CHARACTERS",
    }

    max_archive_bytes: int = 50 * 1024 * 1024
    max_entry_bytes: int = 10 * 1024 * 1024
    max_entries: int = 1000
    max_total_uncompressed_bytes: int = 100 * 1024 * 1024
    max_total_decoded_characters: int = 50_000_000

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise UploadValidationError(f"{name} must be a positive integer")
        if self.max_entry_bytes > self.max_total_uncompressed_bytes:
            raise UploadValidationError(
                "max_entry_bytes must not exceed max_total_uncompressed_bytes"
            )

    @classmethod
    def from_config(cls, config: Mapping) -> "UploadLimits":
        """Parse and validate operator settings from Flask/environment config."""
        defaults = cls()
        values = {}
        for field_name, config_key in cls.CONFIG_KEYS.items():
            value = config.get(config_key, getattr(defaults, field_name))
            if isinstance(value, str):
                stripped = value.strip()
                if not stripped.isdecimal():
                    raise UploadValidationError(
                        f"{config_key} must be a positive decimal integer"
                    )
                value = int(stripped, 10)
            values[field_name] = value
        return cls(**values)

    def as_config(self) -> dict[str, int]:
        """Return normalized values using Flask/operator key names."""
        return {
            config_key: getattr(self, field_name)
            for field_name, config_key in self.CONFIG_KEYS.items()
        }


def _atomic_publish_no_replace(source: Path, destination: Path) -> None:
    """Atomically rename a directory while refusing an existing destination."""
    renameat2 = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    if renameat2 is None:
        raise OSError(errno.ENOTSUP, "Atomic no-replace rename is unavailable")
    renameat2.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    renameat2.restype = ctypes.c_int
    result = renameat2(
        -100,
        os.fsencode(source),
        -100,
        os.fsencode(destination),
        1,
    )
    if result != 0:
        error_number = ctypes.get_errno()
        raise OSError(error_number, os.strerror(error_number), destination)


class UploadStorage:
    """Publish complete uploads beneath a server-controlled durable root."""

    def __init__(self, storage_root: str | Path):
        root = Path(storage_root)
        self._uploads = root / "published"
        self._staging = root / ".staging"

    def publish(
        self,
        archive_path: str | Path,
        *,
        process_name: str,
        limits: UploadLimits,
        encoding: str = "utf-8",
        extension: str = "txt",
        labels: dict | None = None,
    ) -> list[dict]:
        """Validate and atomically retain an archive and its decoded documents."""
        if not process_name:
            raise UploadValidationError("A creating process name is required")
        archive_path = Path(archive_path)
        try:
            archive_size = archive_path.stat().st_size
        except OSError as exc:
            raise UploadValidationError("Uploaded archive is not readable") from exc
        if archive_size > limits.max_archive_bytes:
            raise UploadValidationError(
                f"Archive exceeds max_archive_bytes ({limits.max_archive_bytes})"
            )

        upload_id = uuid.uuid4().hex
        stage = self._staging / uuid.uuid4().hex
        destination = self._uploads / upload_id
        stage.mkdir(parents=True, exist_ok=False)
        try:
            archive_target = stage / "archive.zip"
            copied = 0
            with archive_path.open("rb") as source, archive_target.open("xb") as target:
                while chunk := source.read(min(64 * 1024, limits.max_archive_bytes + 1)):
                    copied += len(chunk)
                    if copied > limits.max_archive_bytes:
                        raise UploadValidationError(
                            f"Archive exceeds max_archive_bytes "
                            f"({limits.max_archive_bytes})"
                        )
                    target.write(chunk)
            documents, manifest_entries = self._decode_entries(
                archive_target,
                upload_id=upload_id,
                limits=limits,
                encoding=encoding,
                extension=extension,
                labels=labels or {},
                stage=stage,
            )
            manifest = {
                "version": 3,
                "uploadId": upload_id,
                "creatingProcess": process_name,
                "encoding": encoding,
                "limits": asdict(limits),
                "entries": manifest_entries,
            }
            (stage / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, sort_keys=True),
                encoding="utf-8",
                newline="",
            )
            self._uploads.mkdir(parents=True, exist_ok=True)
            try:
                _atomic_publish_no_replace(stage, destination)
            except FileExistsError as exc:
                raise UploadValidationError(
                    "Generated upload identity already exists"
                ) from exc
            return documents
        except (OSError, UnicodeError, zipfile.BadZipFile, RuntimeError) as exc:
            raise UploadValidationError(f"ZIP upload could not be published: {exc}") from exc
        finally:
            active_error = sys.exc_info()[0] is not None
            try:
                shutil.rmtree(stage)
            except FileNotFoundError:
                pass
            except OSError as cleanup_error:
                LOGGER.exception(
                    "Failed to clean ZIP upload staging directory '%s'", stage
                )
                if not active_error:
                    raise UploadValidationError(
                        "ZIP upload staging cleanup failed"
                    ) from cleanup_error

    def _decode_entries(
        self,
        archive_path: Path,
        *,
        upload_id: str,
        limits: UploadLimits,
        encoding: str,
        extension: str,
        labels: dict,
        stage: Path,
    ) -> tuple[list[dict], list[dict]]:
        try:
            decoder_factory = codecs.getincrementaldecoder(encoding)
        except LookupError as exc:
            raise UploadValidationError(f"Unknown file encoding: {encoding}") from exc
        for bom in (codecs.BOM_UTF8, codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE):
            decoder = decoder_factory(errors="strict")
            try:
                decoded_bom = decoder.decode(bom, final=True)
            except UnicodeError:
                continue
            if decoded_bom == "":
                raise UploadValidationError(
                    f"Encoding '{encoding}' strips a byte-order mark"
                )

        with zipfile.ZipFile(archive_path, mode="r") as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            if len(names) != len(set(names)):
                raise UploadValidationError("ZIP contains duplicate member names")
            if len(infos) > limits.max_entries:
                raise UploadValidationError(
                    f"ZIP exceeds max_entries ({limits.max_entries})"
                )
            file_infos = [info for info in infos if not info.is_dir()]
            for info in file_infos:
                if info.file_size > limits.max_entry_bytes:
                    raise UploadValidationError(
                        f"ZIP entry exceeds max_entry_bytes ({limits.max_entry_bytes})"
                    )
            members = [
                info
                for info in file_infos
                if Path(info.filename).suffix.lstrip(".") == extension.lstrip(".")
            ]
            if not members:
                raise UploadValidationError(
                    "ZIP contains no supported document members"
                )
            if (
                sum(info.file_size for info in file_infos)
                > limits.max_total_uncompressed_bytes
            ):
                raise UploadValidationError(
                    "ZIP exceeds max_total_uncompressed_bytes "
                    f"({limits.max_total_uncompressed_bytes})"
                )

            document_ids = []
            used_document_ids = set()
            for _ in members:
                for _attempt in range(100):
                    document_id = uuid.uuid4().hex
                    if document_id not in used_document_ids:
                        used_document_ids.add(document_id)
                        document_ids.append(document_id)
                        break
                else:
                    raise UploadValidationError(
                        "Could not generate a unique ZIP entry identity"
                    )

            text_dir = stage / "text"
            text_dir.mkdir()
            documents = []
            manifest_entries = []
            total_characters = 0
            total_uncompressed_bytes = 0
            for info, document_id in zip(members, document_ids, strict=True):
                decoder = decoder_factory(errors="strict")
                chunks: list[str] = []
                bytes_read = 0
                with archive.open(info, mode="r") as source:
                    while chunk := source.read(min(64 * 1024, limits.max_entry_bytes + 1)):
                        bytes_read += len(chunk)
                        total_uncompressed_bytes += len(chunk)
                        if bytes_read > limits.max_entry_bytes:
                            raise UploadValidationError(
                                "ZIP entry expanded beyond max_entry_bytes"
                            )
                        if (
                            total_uncompressed_bytes
                            > limits.max_total_uncompressed_bytes
                        ):
                            raise UploadValidationError(
                                "ZIP expanded beyond max_total_uncompressed_bytes"
                            )
                        decoded = decoder.decode(chunk, final=False)
                        total_characters += len(decoded)
                        if total_characters > limits.max_total_decoded_characters:
                            raise UploadValidationError(
                                "ZIP exceeds max_total_decoded_characters "
                                f"({limits.max_total_decoded_characters})"
                            )
                        chunks.append(decoded)
                final = decoder.decode(b"", final=True)
                total_characters += len(final)
                if total_characters > limits.max_total_decoded_characters:
                    raise UploadValidationError(
                        "ZIP exceeds max_total_decoded_characters "
                        f"({limits.max_total_decoded_characters})"
                    )
                chunks.append(final)
                text = "".join(chunks)
                text_file = f"{document_id}.txt"
                (text_dir / text_file).write_text(
                    text, encoding="utf-8", newline=""
                )
                display_name = Path(info.filename).stem
                reference = {"uploadId": upload_id, "documentId": document_id}
                documents.append(
                    {
                        "name": display_name,
                        "content": text,
                        "label": labels.get(display_name),
                        "uploadReference": reference,
                    }
                )
                manifest_entries.append(
                    {
                        "documentId": document_id,
                        "uploadReference": reference,
                        "name": info.filename,
                        "displayName": display_name,
                        "textFile": f"text/{text_file}",
                    }
                )
            return documents, manifest_entries
