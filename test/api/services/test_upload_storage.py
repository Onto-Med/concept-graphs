import errno
import json
import shutil
import zipfile
from io import BytesIO
from types import SimpleNamespace

import pytest

from src.api.services.upload_storage import (
    UploadLimits,
    UploadStorage,
    UploadValidationError,
)


def _archive(path, entries):
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in entries:
            archive.writestr(name, content)
    return path


def _published(root):
    uploads = root / "published"
    return list(uploads.iterdir()) if uploads.exists() else []


def test_publish_retains_archive_manifest_and_exact_text_outside_process(tmp_path):
    text = "a\r\n😀\r\n"
    source = _archive(tmp_path / "incoming", [("a/report.txt", text)])
    documents = UploadStorage(tmp_path).publish(
        source,
        process_name="process-1",
        limits=UploadLimits(),
    )

    reference = documents[0]["uploadReference"]
    upload_dir = tmp_path / "published" / reference["uploadId"]
    manifest = json.loads((upload_dir / "manifest.json").read_text(encoding="utf-8"))
    with (upload_dir / manifest["entries"][0]["textFile"]).open(
        encoding="utf-8", newline=""
    ) as retained:
        retained_text = retained.read()

    assert documents[0]["name"] == "report"
    assert documents[0]["content"] == text
    assert retained_text == text
    assert (upload_dir / "archive.zip").is_file()
    assert manifest["version"] == 3
    assert "callerIdentity" not in manifest
    assert "owningService" not in manifest
    assert "ownershipContext" not in manifest
    assert manifest["creatingProcess"] == "process-1"
    assert manifest["entries"][0]["uploadReference"] == reference
    assert manifest["entries"][0]["documentId"] == reference["documentId"]

    process_dir = tmp_path / "process-1"
    process_dir.mkdir()
    shutil.rmtree(process_dir)
    assert upload_dir.is_dir()


def test_uploads_with_equal_names_get_independent_random_identities(tmp_path):
    first = _archive(tmp_path / "first", [("one/report.txt", "first")])
    second = _archive(tmp_path / "second", [("two/report.txt", "second")])
    storage = UploadStorage(tmp_path)

    first_doc = storage.publish(
        first,
        process_name="one",
        limits=UploadLimits(),
    )[0]
    second_doc = storage.publish(
        second,
        process_name="two",
        limits=UploadLimits(),
    )[0]

    assert first_doc["name"] == second_doc["name"] == "report"
    assert first_doc["uploadReference"] != second_doc["uploadReference"]
    assert len(_published(tmp_path)) == 2


def test_entry_identity_collision_retries_before_writing_text(monkeypatch, tmp_path):
    source = _archive(
        tmp_path / "collision.zip",
        [("first.txt", "first"), ("second.txt", "second")],
    )
    generated = iter(
        ["upload", "stage", "entry", "entry", "second-entry"]
    )
    monkeypatch.setattr(
        "src.api.services.upload_storage.uuid.uuid4",
        lambda: SimpleNamespace(hex=next(generated)),
    )

    documents = UploadStorage(tmp_path / "durable").publish(
        source,
        process_name="proc",
        limits=UploadLimits(),
    )

    assert [doc["uploadReference"]["documentId"] for doc in documents] == [
        "entry",
        "second-entry",
    ]
    assert [doc["content"] for doc in documents] == ["first", "second"]


def test_entry_identity_collision_exhaustion_fails_without_publication(
    monkeypatch, tmp_path
):
    source = _archive(
        tmp_path / "collision-exhausted.zip",
        [("first.txt", "first"), ("second.txt", "second")],
    )
    generated_count = 0

    def fixed_identity():
        nonlocal generated_count
        generated_count += 1
        values = {1: "upload", 2: "stage"}
        return SimpleNamespace(hex=values.get(generated_count, "entry"))

    monkeypatch.setattr(
        "src.api.services.upload_storage.uuid.uuid4", fixed_identity
    )

    with pytest.raises(UploadValidationError, match="unique ZIP entry identity"):
        UploadStorage(tmp_path / "durable").publish(
            source,
            process_name="proc",
            limits=UploadLimits(),
        )

    assert generated_count == 103
    assert _published(tmp_path / "durable") == []
    staging = tmp_path / "durable" / ".staging"
    assert not staging.exists() or list(staging.iterdir()) == []


def test_upload_identity_collision_never_overwrites_destination(monkeypatch, tmp_path):
    source = _archive(tmp_path / "archive.zip", [("report.txt", "new")])
    existing = tmp_path / "durable" / "published" / "collision"
    existing.mkdir(parents=True)
    marker = existing / "marker"
    marker.write_text("existing", encoding="utf-8")
    generated = iter(["collision", "stage", "entry"])
    monkeypatch.setattr(
        "src.api.services.upload_storage.uuid.uuid4",
        lambda: SimpleNamespace(hex=next(generated)),
    )

    with pytest.raises(UploadValidationError, match="identity already exists"):
        UploadStorage(tmp_path / "durable").publish(
            source,
            process_name="proc",
            limits=UploadLimits(),
        )

    assert marker.read_text(encoding="utf-8") == "existing"
    staging = tmp_path / "durable" / ".staging"
    assert not staging.exists() or list(staging.iterdir()) == []


def test_missing_renameat2_fails_closed_and_cleans_staging(monkeypatch, tmp_path):
    source = _archive(tmp_path / "missing-rename.zip", [("report.txt", "text")])
    monkeypatch.setattr(
        "src.api.services.upload_storage.ctypes.CDLL",
        lambda *args, **kwargs: SimpleNamespace(),
    )

    with pytest.raises(UploadValidationError, match="unavailable"):
        UploadStorage(tmp_path / "durable").publish(
            source,
            process_name="proc",
            limits=UploadLimits(),
        )

    assert _published(tmp_path / "durable") == []
    staging = tmp_path / "durable" / ".staging"
    assert not staging.exists() or list(staging.iterdir()) == []


def test_renameat2_enosys_fails_closed_and_cleans_staging(monkeypatch, tmp_path):
    source = _archive(tmp_path / "enosys.zip", [("report.txt", "text")])

    class UnsupportedRename:
        argtypes = None
        restype = None

        def __call__(self, *args):
            return -1

    monkeypatch.setattr(
        "src.api.services.upload_storage.ctypes.CDLL",
        lambda *args, **kwargs: SimpleNamespace(renameat2=UnsupportedRename()),
    )
    monkeypatch.setattr(
        "src.api.services.upload_storage.ctypes.get_errno", lambda: errno.ENOSYS
    )

    with pytest.raises(UploadValidationError, match="not implemented"):
        UploadStorage(tmp_path / "durable").publish(
            source,
            process_name="proc",
            limits=UploadLimits(),
        )

    assert _published(tmp_path / "durable") == []
    staging = tmp_path / "durable" / ".staging"
    assert not staging.exists() or list(staging.iterdir()) == []


def test_entry_count_includes_directories_and_accepts_exact_boundary(tmp_path):
    source = _archive(
        tmp_path / "directories.zip",
        [("folder/", ""), ("folder/report.txt", "text")],
    )
    storage = UploadStorage(tmp_path / "durable")

    with pytest.raises(UploadValidationError, match="max_entries"):
        storage.publish(
            source,
            process_name="proc",
            limits=UploadLimits(max_entries=1),
        )

    documents = storage.publish(
        source,
        process_name="proc",
        limits=UploadLimits(max_entries=2),
    )
    assert [document["content"] for document in documents] == ["text"]


def test_bom_is_preserved_and_bom_stripping_codec_is_rejected(tmp_path):
    text = "\ufeffreport"
    source = _archive(tmp_path / "bom.zip", [("report.txt", text)])

    preserved_root = tmp_path / "preserved"
    documents = UploadStorage(preserved_root).publish(
        source,
        process_name="proc",
        limits=UploadLimits(),
    )
    reference = documents[0]["uploadReference"]
    manifest = json.loads(
        (
            preserved_root
            / "published"
            / reference["uploadId"]
            / "manifest.json"
        ).read_text(encoding="utf-8")
    )
    text_path = (
        preserved_root
        / "published"
        / reference["uploadId"]
        / manifest["entries"][0]["textFile"]
    )
    with text_path.open(encoding="utf-8", newline="") as retained:
        assert retained.read() == text
    assert documents[0]["content"] == text

    with pytest.raises(UploadValidationError, match="strips a byte-order mark"):
        UploadStorage(tmp_path / "rejected").publish(
            source,
            process_name="proc",
            limits=UploadLimits(),
            encoding="utf-8-sig",
        )
    assert _published(tmp_path / "rejected") == []


def test_archive_without_supported_members_is_rejected_before_publication(tmp_path):
    source = _archive(tmp_path / "unsupported.zip", [("report.bin", b"data")])

    with pytest.raises(UploadValidationError, match="no supported document members"):
        UploadStorage(tmp_path / "durable").publish(
            source,
            process_name="proc",
            limits=UploadLimits(),
        )

    assert _published(tmp_path / "durable") == []
    staging = tmp_path / "durable" / ".staging"
    assert not staging.exists() or list(staging.iterdir()) == []


def test_duplicate_member_names_are_rejected_without_partial_publication(tmp_path):
    archive_path = tmp_path / "duplicate"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("same.txt", "one")
        archive.writestr("same.txt", "two")

    with pytest.raises(UploadValidationError, match="duplicate"):
        UploadStorage(tmp_path).publish(
            archive_path,
            process_name="proc",
            limits=UploadLimits(),
        )

    assert _published(tmp_path) == []


@pytest.mark.parametrize(
    ("limits", "entries", "message"),
    [
        (UploadLimits(max_archive_bytes=1), [("a.txt", "text")], "Archive"),
        (UploadLimits(max_entry_bytes=3), [("a.txt", "text")], "entry"),
        (UploadLimits(max_entries=1), [("a.txt", "a"), ("b.txt", "b")], "entries"),
        (
            UploadLimits(
                max_entry_bytes=2, max_total_uncompressed_bytes=3
            ),
            [("a.txt", "ab"), ("b.txt", "cd")],
            "uncompressed",
        ),
        (
            UploadLimits(max_total_decoded_characters=3),
            [("a.txt", "😀😀😀😀")],
            "decoded",
        ),
    ],
)
def test_limits_reject_without_partial_publication(tmp_path, limits, entries, message):
    source = _archive(tmp_path / "limited", entries)

    with pytest.raises(UploadValidationError, match=message):
        UploadStorage(tmp_path).publish(
            source,
            process_name="proc",
            limits=limits,
        )

    assert _published(tmp_path) == []


def test_total_uncompressed_limit_counts_unselected_members(tmp_path):
    source = _archive(
        tmp_path / "mixed",
        [("selected.txt", "a"), ("unselected.bin", "1234")],
    )

    with pytest.raises(UploadValidationError, match="uncompressed"):
        UploadStorage(tmp_path).publish(
            source,
            process_name="proc",
            limits=UploadLimits(
                max_entry_bytes=4, max_total_uncompressed_bytes=4
            ),
        )

    assert _published(tmp_path) == []


def test_operator_config_parsing_is_centralized_and_normalized():
    limits = UploadLimits.from_config(
        {
            "ZIP_MAX_ARCHIVE_BYTES": "100",
            "ZIP_MAX_ENTRY_BYTES": "20",
            "ZIP_MAX_ENTRIES": "3",
            "ZIP_MAX_TOTAL_UNCOMPRESSED_BYTES": "40",
            "ZIP_MAX_TOTAL_DECODED_CHARACTERS": "30",
        }
    )

    assert limits == UploadLimits(
        max_archive_bytes=100,
        max_entry_bytes=20,
        max_entries=3,
        max_total_uncompressed_bytes=40,
        max_total_decoded_characters=30,
    )
    assert limits.as_config()["ZIP_MAX_ARCHIVE_BYTES"] == 100


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"ZIP_MAX_ENTRIES": True}, "positive integer"),
        ({"ZIP_MAX_ENTRIES": 0}, "positive integer"),
        ({"ZIP_MAX_ENTRIES": -1}, "positive integer"),
        ({"ZIP_MAX_ENTRIES": 1.5}, "positive integer"),
        ({"ZIP_MAX_ENTRIES": "1.5"}, "positive decimal integer"),
        (
            {
                "ZIP_MAX_ENTRY_BYTES": 11,
                "ZIP_MAX_TOTAL_UNCOMPRESSED_BYTES": 10,
            },
            "must not exceed",
        ),
    ],
)
def test_operator_config_rejects_invalid_or_incoherent_limits(config, message):
    with pytest.raises(UploadValidationError, match=message):
        UploadLimits.from_config(config)


def test_publication_failure_cleans_staging_and_publishes_nothing(
    monkeypatch, tmp_path
):
    source = _archive(tmp_path / "archive", [("a.txt", "a")])

    def fail_rename(*args):
        raise OSError("rename failed")

    monkeypatch.setattr(
        "src.api.services.upload_storage._atomic_publish_no_replace", fail_rename
    )
    with pytest.raises(UploadValidationError, match="rename failed"):
        UploadStorage(tmp_path).publish(
            source,
            process_name="proc",
            limits=UploadLimits(),
        )

    assert _published(tmp_path) == []
    staging = tmp_path / ".staging"
    assert not staging.exists() or list(staging.iterdir()) == []


def test_cleanup_failure_logs_without_masking_publication_error(
    monkeypatch, tmp_path, caplog
):
    source = _archive(tmp_path / "archive", [("a.txt", "a")])

    def fail_publish(*args):
        raise OSError("publication failed")

    def fail_cleanup(*args):
        raise OSError("cleanup failed")

    monkeypatch.setattr(
        "src.api.services.upload_storage._atomic_publish_no_replace", fail_publish
    )
    monkeypatch.setattr(
        "src.api.services.upload_storage.shutil.rmtree", fail_cleanup
    )

    with pytest.raises(UploadValidationError, match="publication failed"):
        UploadStorage(tmp_path / "durable").publish(
            source,
            process_name="proc",
            limits=UploadLimits(),
        )

    assert "Failed to clean ZIP upload staging directory" in caplog.text
    assert _published(tmp_path / "durable") == []


def test_cleanup_failure_surfaces_when_no_prior_error(monkeypatch, tmp_path):
    source = _archive(tmp_path / "archive", [("a.txt", "a")])

    monkeypatch.setattr(
        "src.api.services.upload_storage._atomic_publish_no_replace",
        lambda *args: None,
    )
    monkeypatch.setattr(
        "src.api.services.upload_storage.shutil.rmtree",
        lambda *args: (_ for _ in ()).throw(OSError("cleanup failed")),
    )

    with pytest.raises(UploadValidationError, match="staging cleanup failed"):
        UploadStorage(tmp_path / "durable").publish(
            source,
            process_name="proc",
            limits=UploadLimits(),
        )

    assert _published(tmp_path / "durable") == []


def test_malformed_archive_publishes_nothing(tmp_path):
    source = tmp_path / "bad"
    source.write_bytes(BytesIO(b"not zip").getvalue())

    with pytest.raises(UploadValidationError):
        UploadStorage(tmp_path).publish(
            source,
            process_name="proc",
            limits=UploadLimits(),
        )

    assert _published(tmp_path) == []
