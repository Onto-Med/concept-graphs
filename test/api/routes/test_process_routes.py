import copy
import json
from types import SimpleNamespace

import pytest
from flask import Flask

from src.api.routes.processes import create_process_blueprint


def _client(tmp_path, running):
    app = Flask(__name__)
    app.register_blueprint(
        create_process_blueprint(
            app,
            SimpleNamespace(running=running, threads={}),
            SimpleNamespace(active_objects={}),
            SimpleNamespace(file_storage_dir=tmp_path),
        )
    )
    return app.test_client()


@pytest.mark.parametrize(
    "binding",
    [
        {
            "kind": "server",
            "dataSourceId": "TOP Default Text Source Stem",
            "index": "documents_stem",
        },
        {"kind": "zip", "uploadId": "original-upload-id"},
    ],
)
def test_process_endpoints_expose_stored_binding_without_mutation(tmp_path, binding):
    process_dir = tmp_path / "base_analysis"
    process_dir.mkdir()
    binding_file = process_dir / "input.json"
    binding_file.write_text(json.dumps(binding), encoding="utf-8")
    original_bytes = binding_file.read_bytes()
    status = [{"name": "integration", "rank": 5, "status": "finished"}]
    running = {"base_analysis": {"name": "base_analysis", "status": status, "extra": 1}}
    original = copy.deepcopy(running)
    client = _client(tmp_path, running)
    expected = {**original["base_analysis"], "input": binding}

    listing = client.get("/processes")
    response = client.get("/status?process=Base-Analysis")

    assert listing.status_code == response.status_code == 200
    assert listing.json == {"processes": [expected]}
    assert response.json == expected
    assert running == original
    assert running["base_analysis"]["status"] is status
    assert binding_file.read_bytes() == original_bytes
    assert sorted(p.name for p in process_dir.iterdir()) == ["input.json"]


@pytest.mark.parametrize(
    "stored",
    [
        None,
        b"not json",
        b'{}',
        b'{"kind":"server","dataSourceId":"source"}',
        b'{"kind":"zip"}',
        b'{"kind":"zip","uploadId":" "}',
        b'\xff',
    ],
)
def test_missing_or_invalid_binding_keeps_status_and_returns_null(tmp_path, stored):
    process_dir = tmp_path / "legacy"
    process_dir.mkdir()
    binding_file = process_dir / "input.json"
    if stored is not None:
        binding_file.write_bytes(stored)
    running = {
        "legacy": {
            "name": "legacy",
            "status": [{"name": "data", "rank": 1, "status": "finished"}],
        }
    }
    original = copy.deepcopy(running)
    client = _client(tmp_path, running)
    expected = {**original["legacy"], "input": None}

    listing = client.get("/processes")
    response = client.get("/status?process=legacy")

    assert listing.status_code == response.status_code == 200
    assert listing.json == {"processes": [expected]}
    assert response.json == expected
    assert running == original
    if stored is None:
        assert not binding_file.exists()
    else:
        assert binding_file.read_bytes() == stored


def test_empty_and_unknown_process_responses_unchanged(tmp_path):
    client = _client(tmp_path, {})
    listing = client.get("/processes")
    assert listing.status_code == 404
    assert listing.json == "No saved processes."
    for query, name in [("", "default"), ("?process=Not-Here", "not_here")]:
        response = client.get("/status" + query)
        assert response.status_code == 404
        assert response.json == {
            "name": name,
            "error": f"No such (running) process: '{name}'",
        }
    response = client.delete("/processes/Not-Here/delete")
    assert response.status_code == 404
    assert response.text == "There is no such process 'not_here'.\n"
