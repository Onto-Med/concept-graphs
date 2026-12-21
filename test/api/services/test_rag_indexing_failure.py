"""Exercise RAG failure lifecycle/status with generated chunks and a mocked SDK."""

import logging
from http.client import RemoteDisconnected
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from flask import Flask
from marqo.errors import BackendCommunicationError, BackendTimeoutError, MarqoWebError
from requests.exceptions import ConnectionError as RequestsConnectionError
from requests.exceptions import HTTPError, ReadTimeout
from urllib3.exceptions import MaxRetryError, ProtocolError, ReadTimeoutError

from src.api.context import ActiveRAG
from src.api.routes.status import create_status_blueprint
from src.api.services import rag_vectorstore as service
from src.rag.embedding_stores.marqo import ChunkIndexingError, MarqoChunkEmbeddingStore
from src.rag.provenance import flatten


def _wrapped_transport_error(kind):
    if kind == "cause_read_timeout":
        reason = ReadTimeoutError(None, "http://private/SECRET", "private body vectors SECRET")
    elif kind == "cause_refused":
        reason = MaxRetryError(None, "http://private/SECRET", reason=ConnectionRefusedError(111, "private SECRET"))
    elif kind == "remote_close":
        reason = ProtocolError("private payload SECRET", RemoteDisconnected("private SECRET"))
    else:
        reason = ProtocolError("private payload SECRET", ConnectionResetError(104, "private SECRET"))
    connection = RequestsConnectionError(reason)
    error = BackendCommunicationError("private URL headers documents vectors SECRET")
    error.__cause__ = connection
    return error


class FakeSplitter:
    def __init__(self, chunk_size=400, chunk_overlap=100):
        pass

    def split_preprocessed_sentences(self, documents, **kwargs):
        return [(["private document"], {"doc_id": "private-id", "doc_index": 0})]


@pytest.mark.parametrize("outcome", [
    "rejected", "missing", "transport", "stats", "count", "empty", "success",
    "read_timeout", "sdk_timeout", "sdk_http", "http_error", "unsafe_metadata",
    "cause_reset", "cause_read_timeout", "cause_refused", "cause_verification",
])
def test_fill_bulk_outcomes_update_status_without_leaking(monkeypatch, tmp_path, caplog, outcome):
    store = MarqoChunkEmbeddingStore.__new__(MarqoChunkEmbeddingStore)
    store._index_name = "basic_nlp_rag"
    store._client = Mock()
    store.completion_identity = Mock(return_value="public-store-identity")
    store.validate_contract = Mock()
    artifact_dir = tmp_path / "basic_nlp"
    artifact_dir.mkdir()
    for suffix in ("pickle", "spacy"):
        (artifact_dir / f"basic_nlp_data.{suffix}").write_bytes(b"generated trusted fixture; never deserialized")
    sdk_index = store._client.index.return_value
    sdk_index.add_documents.return_value = {
        "errors": False, "items": [{"_id": "private-id", "status": 201}]
    }
    count = 0 if outcome == "empty" else 1
    sdk_index.get_stats.side_effect = [
        {"numberOfDocuments": 0}, {"numberOfDocuments": count},
        {"numberOfDocuments": count}, {"numberOfDocuments": count},
    ]
    if outcome == "rejected":
        sdk_index.add_documents.return_value = {
            "errors": True,
            "items": [{"status": 400, "code": "invalid_argument", "error": "private SECRET"}],
        }
    elif outcome == "missing":
        sdk_index.add_documents.return_value = None
    elif outcome == "transport":
        sdk_index.add_documents.side_effect = RuntimeError("credential=SECRET private text")
    elif outcome in {"read_timeout", "sdk_timeout", "sdk_http", "http_error", "unsafe_metadata"}:
        exceptions = {
            "read_timeout": ReadTimeout("private URL credential=SECRET"),
            "sdk_timeout": BackendTimeoutError("private URL credential=SECRET"),
            "sdk_http": MarqoWebError(
                "private body SECRET", status_code=503, code="internal",
            ),
            "http_error": HTTPError(
                "private URL SECRET",
                response=SimpleNamespace(status_code=502, text="private SECRET", headers={"secret": "SECRET"}),
            ),
            "unsafe_metadata": MarqoWebError(
                "private SECRET", status_code="SECRET", code="private SECRET",
            ),
        }
        sdk_index.add_documents.side_effect = exceptions[outcome]
        sdk_index.get_stats.side_effect = [
            {"numberOfDocuments": 0}, {"numberOfDocuments": 64}, {"numberOfDocuments": 64},
        ]
    elif outcome in {"cause_reset", "cause_read_timeout", "cause_refused", "cause_verification"}:
        cause = _wrapped_transport_error(outcome)
        stats = {"numberOfDocuments": 64}
        if outcome == "cause_verification":
            sdk_index.get_stats.side_effect = [{"numberOfDocuments": 0}, cause, stats, stats]
        else:
            sdk_index.add_documents.side_effect = cause
            sdk_index.get_stats.side_effect = [{"numberOfDocuments": 0}, stats, stats]
    elif outcome == "stats":
        sdk_index.get_stats.side_effect = [
            {"numberOfDocuments": 0}, RuntimeError("SECRET private server URL"),
            {"numberOfDocuments": 1}, {"numberOfDocuments": 1},
        ]
    elif outcome == "count":
        sdk_index.get_stats.side_effect = [
            {"numberOfDocuments": 0}, RuntimeError("SECRET private server URL"),
            {"numberOfDocuments": 1}, {"numberOfDocuments": 1},
        ]
    # No index reset/delete, DATA loading, splitting libraries, or external artifacts.
    monkeypatch.setattr(store, "reset_index", Mock())
    monkeypatch.setattr(service, "PreprocessedSpacyTextSplitter", FakeSplitter)
    monkeypatch.setattr(
        service.FactoryLoader, "with_active_objects",
        Mock(return_value=SimpleNamespace(processed_docs=[object()])),
    )
    active = ActiveRAG(rag=None, vectorstore=store, process="basic_nlp")
    rag = SimpleNamespace(active_by_process={"basic_nlp": active})
    with caplog.at_level(logging.INFO):
        result = service.fill_chunk_vectorstore(
            "basic_nlp", rag, SimpleNamespace(file_storage_dir=str(tmp_path)),
            SimpleNamespace(active_objects={}),
        )
    sdk_index.add_documents.assert_called_once_with(
        documents=[{"text": "private document", "chunk_index": 0, "doc_id": "private-id", **flatten({"doc_index": 0}, None)}],
        client_batch_size=64,
    )
    assert result is (outcome == "success")
    assert active.initializing is False
    assert active.ready is (outcome == "success")
    assert (active.error is None) is (outcome == "success")
    assert "SECRET" not in caplog.text
    assert "private" not in caplog.text
    if outcome not in {"success", "empty", "stats", "count", "cause_verification"}:
        assert "Submitted" not in caplog.text
    if outcome != "success":
        stage = "verification" if outcome in {"stats", "count", "empty", "cause_verification"} else "submission"
        assert f"during {stage}:" in active.error
    expected_diagnostics = {
        "transport": "exception_class=RuntimeError",
        "stats": "exception_class=RuntimeError",
        "count": "exception_class=RuntimeError",
        "read_timeout": "exception_class=ReadTimeout;",
        "sdk_timeout": "exception_class=BackendTimeoutError status_code=500 code=backend_timeout_error",
        "sdk_http": "exception_class=MarqoWebError status_code=503 code=internal",
        "http_error": "exception_class=HTTPError status_code=502",
        "unsafe_metadata": "exception_class=MarqoWebError;",
        "cause_reset": "cause_classes=ConnectionError>ProtocolError>ConnectionResetError errno=104",
        "cause_read_timeout": "cause_classes=ConnectionError>ReadTimeoutError",
        "cause_refused": "cause_classes=ConnectionError>MaxRetryError>ConnectionRefusedError errno=111",
        "cause_verification": "cause_classes=ConnectionError>ProtocolError>ConnectionResetError errno=104",
    }
    if outcome in expected_diagnostics:
        assert expected_diagnostics[outcome] in active.error
        assert expected_diagnostics[outcome] in caplog.text
    assert ("Finished RAG indexing" in caplog.text) is (outcome == "success")

    app = Flask(__name__)
    app.register_blueprint(create_status_blueprint(app, rag, SimpleNamespace(file_storage_dir=str(tmp_path))))
    response = app.test_client().get("/status/rag?process=basic_nlp")
    assert response.status_code == 200
    assert response.json["active"] is (outcome == "success")
    assert response.json["initializing"] is False
    assert response.json["error"] == active.error
    if outcome in {
        "read_timeout", "sdk_timeout", "sdk_http", "http_error", "unsafe_metadata",
        "cause_reset", "cause_read_timeout", "cause_refused", "cause_verification",
    }:
        assert response.json["supportsExactDocumentScope"] is False
        assert response.json["vectorstore_filled"] is True
        assert response.json["vectorstore_document_count"] == 64
    assert "SECRET" not in response.get_data(as_text=True)
    assert "private" not in response.get_data(as_text=True)


def test_remote_close_cause_types_without_messages():
    detail = service._failure_detail(_wrapped_transport_error("remote_close"))
    assert "cause_classes=ConnectionError>ProtocolError>RemoteDisconnected" in detail
    assert "status_code=500 code=backend_communication_error" in detail
    assert "errno=" not in detail
    assert "private" not in detail and "SECRET" not in detail


def test_controlled_chunk_error_message_remains_unchanged():
    error = ChunkIndexingError("controlled count-only diagnostic")
    error.__cause__ = _wrapped_transport_error("cause_reset")
    assert service._failure_detail(error) == "controlled count-only diagnostic"


def test_cycle_dedup_properties_and_stringification_are_safe():
    class ProbeError(Exception):
        def __str__(self):
            raise AssertionError("must not stringify")

        def __repr__(self):
            raise AssertionError("must not repr")

        @property
        def reason(self):
            raise AssertionError("must not evaluate reason property")

        @property
        def errno(self):
            raise AssertionError("must not evaluate errno property")

        @property
        def args(self):
            raise AssertionError("must read built-in args descriptor")

        @property
        def __dict__(self):
            raise AssertionError("must read built-in dictionary descriptor")

    outer = BackendCommunicationError("private SECRET")
    probe = ProbeError("http://private/SECRET", {"headers": "SECRET", "vectors": [1, 2]})
    outer.__cause__ = probe
    outer.__context__ = probe
    probe.__cause__ = outer
    probe.__context__ = probe
    assert service._failure_detail(outer).endswith(
        "cause_classes=ProbeError; details omitted. Check Marqo error logs and index settings."
    )


def test_long_chain_visits_at_most_seven_exception_objects():
    outer = BackendCommunicationError("private SECRET")
    current = outer
    for number in range(20):
        child = type(f"Cause{number}", (Exception,), {})("private SECRET")
        current.__cause__ = child
        current = child
    current.errno = 104
    detail = service._failure_detail(outer)
    assert "cause_classes=Cause0>Cause1>Cause2>Cause3>Cause4>Cause5;" in detail
    assert "Cause6" not in detail and "errno=" not in detail
    assert "SECRET" not in detail


def test_only_first_four_argument_entries_are_considered():
    arguments = [type(f"Argument{number}", (Exception,), {})("private SECRET") for number in range(20)]
    for argument in arguments[:4]:
        argument.args = (type("NestedArgument", (Exception,), {})("private SECRET"),)
    detail = service._failure_detail(RuntimeError(*arguments))
    assert "cause_classes=Argument0>Argument1>Argument2>Argument3;" in detail
    assert "Argument4" not in detail and "NestedArgument" not in detail and "SECRET" not in detail


def test_nonexception_arguments_and_reason_are_not_introspected():
    class NonException:
        @property
        def __class__(self):
            raise AssertionError("must check actual type, not a spoofed class")

        def __str__(self):
            raise AssertionError("must not stringify")

        def __repr__(self):
            raise AssertionError("must not repr")

    error = RuntimeError("private SECRET", NonException(), {"private": "SECRET"})
    error.reason = NonException()
    assert service._exception_cause_metadata(error) == ""


@pytest.mark.parametrize("number", [True, False, "104", 0, -1, 65536, 104.0])
def test_untrusted_or_invalid_errno_is_ignored(number):
    error = RuntimeError("private SECRET")
    error.errno = number
    detail = service._failure_detail(error)
    assert "errno=" not in detail and "SECRET" not in detail


def test_errno_int_subclass_is_not_converted_or_formatted():
    class UntrustedInt(int):
        def __int__(self):
            raise AssertionError("must not coerce")

        def __str__(self):
            raise AssertionError("must not stringify")

    error = RuntimeError("private SECRET")
    error.errno = UntrustedInt(104)
    assert "errno=" not in service._failure_detail(error)


def test_errno_priority_is_first_valid_outer_then_stable_cause_order():
    outer = RuntimeError("private SECRET")
    outer.errno = 104
    outer.__cause__ = ConnectionRefusedError(111, "private SECRET")
    assert "errno=104;" in service._failure_detail(outer)
    del outer.errno
    assert "errno=111;" in service._failure_detail(outer)


@pytest.mark.parametrize("name", ["private/SECRET", "x" * 81, "ÜnicodeError"])
def test_unsafe_class_names_use_existing_sanitization(name):
    outer = RuntimeError("private SECRET")
    outer.__cause__ = type(name, (Exception,), {})("private SECRET")
    detail = service._failure_detail(outer)
    assert "cause_classes=Exception;" in detail
    assert name not in detail and "SECRET" not in detail
