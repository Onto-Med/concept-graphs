"""Local-only coverage of the API JSON-string -> client -> GUI boundary."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import requests
from flask import Flask

from src.gui import app as gui
from src.gui.api_client import APIError, ConceptGraphsClient
from src.rag.index_state import IndexState


@pytest.mark.parametrize(
    ("filled", "running", "status", "message"),
    [
        (False, False, 200, "Starting initializing RAG component."),
        (True, False, 200, "Initialized RAG component."),
        (
            False,
            True,
            202,
            "There already seems to be an initialization thread running for process corpus. "
            "Please wait for it to finish.",
        ),
    ],
)
def test_init_json_string_is_decoded_once_and_displayed_as_text(
    monkeypatch, tmp_path, filled, running, status, message
):
    import src.api.routes.rag as routes

    vectorstore = Mock()
    vectorstore.is_filled.return_value = filled
    vectorstore.document_count.return_value = 1 if filled else 0
    vectorstore.completion_identity.return_value = "generated-store"
    storage = SimpleNamespace(file_storage_dir=tmp_path)
    directory = tmp_path / "corpus"
    directory.mkdir()
    for suffix in ("pickle", "spacy"):
        (directory / f"corpus_data.{suffix}").write_bytes(b"trusted generated fixture")
    if filled:
        IndexState(storage, "corpus", vectorstore).write("complete", 1)
    monkeypatch.setattr(routes, "initialize_chunk_vectorstore", Mock(return_value=vectorstore))
    monkeypatch.setattr(routes, "RAG", Mock())
    # Never start indexing, contact services, or sleep.
    thread = Mock()
    thread.return_value = False
    thread.is_alive.return_value = running
    monkeypatch.setattr(routes, "StoppableThread", Mock(return_value=thread))
    processes = SimpleNamespace(threads={"rag_fill_vectorstore_corpus": thread} if running else {})
    app = Flask(__name__)
    app.register_blueprint(
        routes.create_rag_blueprint(SimpleNamespace(active_by_process={}), processes, storage, None)
    )
    response = app.test_client().post("/rag/init?process=corpus", json={"language": "en"})
    assert response.status_code == status
    assert response.content_type == "application/json"
    assert response.get_json() == message
    assert response.data.startswith(b'"')  # Wire body is a valid JSON string, not raw text.

    http_response = requests.Response()
    http_response.status_code = response.status_code
    http_response.headers["Content-Type"] = response.content_type
    http_response._content = response.data
    post = Mock(return_value=http_response)
    monkeypatch.setattr("src.gui.api_client.requests.post", post)
    text, json_display = Mock(), Mock()
    monkeypatch.setattr(gui.st, "text", text)
    monkeypatch.setattr(gui.st, "json", json_display)

    payload = ConceptGraphsClient("http://unused.invalid").init_rag("corpus", {"language": "en"})
    gui.show_api_response(payload)

    text.assert_called_once_with(message)
    json_display.assert_not_called()
    if not filled and not running:
        thread.start.assert_called_once()
    else:
        thread.start.assert_not_called()


def test_structured_response_still_uses_json(monkeypatch):
    text, json_display = Mock(), Mock()
    monkeypatch.setattr(gui.st, "text", text)
    monkeypatch.setattr(gui.st, "json", json_display)
    payload = {"active": True}
    gui.show_api_response(payload)
    json_display.assert_called_once_with(payload)
    text.assert_not_called()


def test_json_string_error_payload_is_displayed_as_text(monkeypatch):
    monkeypatch.setattr(gui.st, "error", Mock())
    monkeypatch.setattr(gui.st, "caption", Mock())
    text, json_display = Mock(), Mock()
    monkeypatch.setattr(gui.st, "text", text)
    monkeypatch.setattr(gui.st, "json", json_display)
    gui.show_error(APIError(400, "RAG config couldn't be parsed.", "RAG config couldn't be parsed."))
    text.assert_called_once_with("RAG config couldn't be parsed.")
    json_display.assert_not_called()


def test_question_client_sends_explicit_scope_and_preserves_empty_allowlist(monkeypatch):
    response = Mock(status_code=200, headers={"Content-Type": "application/json"})
    response.json.return_value = {"answer": "No sources", "scope": "documents", "retrievalOutcome": "no_sources", "citations": []}
    post = Mock(return_value=response)
    monkeypatch.setattr("src.gui.api_client.requests.post", post)
    client = ConceptGraphsClient("http://unused.invalid")
    assert client.ask_rag("corpus", "question", "documents", []) == response.json.return_value
    assert post.call_args.kwargs["json"] == {"scope": "documents", "documentReferences": []}
    client.ask_rag("corpus", "question")
    assert post.call_args.kwargs["json"] == {"scope": "corpus"}


def test_typed_answer_and_snippets_are_plain_nonopenable(monkeypatch):
    from unittest.mock import MagicMock
    text, json_display, caption = Mock(), Mock(), Mock()
    monkeypatch.setattr(gui.st, "text", text)
    monkeypatch.setattr(gui.st, "json", json_display)
    monkeypatch.setattr(gui.st, "caption", caption)
    monkeypatch.setattr(gui.st, "markdown", Mock())
    monkeypatch.setattr(gui.st, "expander", MagicMock())
    ref = {"dataSourceId": "s", "index": "concrete", "documentId": "es-id"}
    gui.show_rag_answer({"answer": "answer", "scope": "corpus", "retrievalOutcome": "sources_found", "citations": [
        {"id": "passage-0", "reference": ref, "documentName": "<plain>", "snippet": "<snippet>"},
        {"id": "passage-1", "snippet": "unbound"},
    ]})
    assert [call.args[0] for call in text.call_args_list] == ["answer", "<plain>", "<snippet>", "unbound"]
    json_display.assert_called_once_with(ref)
    assert caption.call_count == 2
