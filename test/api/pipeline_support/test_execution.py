from types import SimpleNamespace

from flask import Flask

from src.api.pipeline_support.execution import pipeline_response


class FakeThread:
    def __init__(self):
        self.joined = False

    def join(self):
        self.joined = True


def _context(tmp_path):
    return SimpleNamespace(
        app=Flask(__name__),
        processes=SimpleNamespace(
            running={"proc": {"status": [{"name": "data", "status": "started"}]}}
        ),
        storage=SimpleNamespace(file_storage_dir=tmp_path),
    )


def test_started_pipeline_response_returns_upload_references(tmp_path):
    app_context = _context(tmp_path)
    references = [{"uploadId": "upload", "documentId": "document"}]

    with app_context.app.app_context():
        response, status = pipeline_response(
            app_context,
            SimpleNamespace(process_name="proc", return_statistics=False),
            FakeThread(),
            references,
        )

    assert status == 202
    assert response.json["uploadReferences"] == references


def test_statistics_pipeline_response_returns_upload_references(
    monkeypatch, tmp_path
):
    app_context = _context(tmp_path)
    references = [{"uploadId": "upload", "documentId": "document"}]
    thread = FakeThread()
    monkeypatch.setattr(
        "src.api.pipeline_support.execution.graph_get_statistics",
        lambda **kwargs: {"documents": 1},
    )

    with app_context.app.app_context():
        response, status = pipeline_response(
            app_context,
            SimpleNamespace(process_name="proc", return_statistics=True),
            thread,
            references,
        )

    assert status == 200
    assert thread.joined is True
    assert response.json["uploadReferences"] == references
    assert response.json["documents"] == 1
