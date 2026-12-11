"""Flask test client tests for every AmesDraw HTTP endpoint."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from backend.config import Settings
from backend.main import create_app


@pytest.fixture()
def client(tmp_path: Path):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    base = Path(__file__).resolve().parents[3]
    settings = Settings(
        base_dir=base,
        data_dir=tmp_path / "data",
        models_dir=models_dir,
        frontend_dir=base / "frontend",
        templates_dir=base / "backend" / "templates",
        prompt_path=base / "backend" / "llm" / "prompts" / "explain_system.txt",
        ollama_host="http://localhost:11434",
        ollama_model="qwen3:8b",
        ollama_timeout=10,
        host="127.0.0.1",
        port=5050,
        default_threshold=0.50,
        log_level="WARNING",
    )
    app = create_app(settings)
    app.config["TESTING"] = True
    return app.test_client(), app


def test_index_serves_html(client) -> None:
    test_client, _ = client
    resp = test_client.get("/")
    assert resp.status_code == 200
    assert b"AmesDraw" in resp.data


def test_status_endpoint(client) -> None:
    test_client, app = client
    mock_ollama = MagicMock()
    mock_ollama.list_models.return_value = []
    mock_ollama.is_reachable.return_value = False
    app.extensions["ollama_client"] = mock_ollama

    resp = test_client.get("/api/status")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ollama_up"] is False
    assert data["ml_available"] is False
    assert data["models_available"] == []


def test_predict_and_validation_errors(client) -> None:
    test_client, _ = client

    resp = test_client.post("/api/predict", json={"smiles": "c1ccccc1[N+](=O)[O-]"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["mode"] == "rule_based"
    assert data["overall"]["positive"] is True
    assert len(data["tasks"]) == 16
    assert "<svg" in data["svg"]

    resp_bad = test_client.post("/api/predict", json={"smiles": "invalid_smiles!!"})
    assert resp_bad.status_code == 400
    assert "error" in resp_bad.get_json()

    resp_thresh = test_client.post("/api/predict", json={"smiles": "CCO", "threshold": 0.99})
    assert resp_thresh.status_code == 400


def test_oversized_body_rejected(client) -> None:
    test_client, _ = client
    big_payload = json.dumps({"smiles": "C" * 25000})
    resp = test_client.post("/api/predict", data=big_payload, content_type="application/json")
    assert resp.status_code == 413
    assert "error" in resp.get_json()


def test_resolve_endpoint_smiles_and_bad_input(client) -> None:
    test_client, _ = client
    resp = test_client.post("/api/resolve", json={"query": "c1ccccc1"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["source"] == "smiles"
    assert data["verified"] is True

    resp_empty = test_client.post("/api/resolve", json={"query": ""})
    assert resp_empty.status_code == 400

    resp_name = test_client.post("/api/name", json={"smiles": "Nc1ccccc1"})
    assert resp_name.status_code == 200
    assert resp_name.get_json()["name"] == "Aniline"


def test_explain_and_chat_ollama_down_and_mock_stream(client) -> None:
    test_client, app = client
    pred = test_client.post("/api/predict", json={"smiles": "c1ccccc1[N+](=O)[O-]"}).get_json()

    # Ollama down -> 502
    down_client = MagicMock()
    down_client.is_reachable.return_value = False
    app.extensions["ollama_client"] = down_client

    r1 = test_client.post("/api/explain", json={"prediction": pred})
    assert r1.status_code == 502
    assert "error" in r1.get_json()

    r2 = test_client.post(
        "/api/chat",
        json={"prediction": pred, "messages": [{"role": "user", "content": "Why?"}]},
    )
    assert r2.status_code == 502

    # Ollama up -> SSE stream
    up_client = MagicMock()
    up_client.is_reachable.return_value = True
    up_client.explain_result.return_value = iter(["Nitro group ", "triggers TA98."])
    up_client.chat_followup.return_value = iter(["Focus on ", "TA98."])
    app.extensions["ollama_client"] = up_client

    r3 = test_client.post("/api/explain", json={"prediction": pred})
    assert r3.status_code == 200
    assert "text/event-stream" in r3.content_type
    assert b"Nitro group " in r3.data

    r4 = test_client.post(
        "/api/chat",
        json={"prediction": pred, "messages": [{"role": "user", "content": "Why?"}]},
    )
    assert r4.status_code == 200
    assert b"Focus on " in r4.data


def test_report_endpoint_returns_html(client) -> None:
    test_client, _ = client
    pred = test_client.post("/api/predict", json={"smiles": "CC(=O)Oc1ccccc1C(=O)O"}).get_json()
    resp = test_client.post("/api/report", json={"prediction": pred, "explanation": "Low risk."})
    assert resp.status_code == 200
    assert "text/html" in resp.content_type
    assert b"AmesDraw Mutagenicity Screening Report" in resp.data
    assert b"Low risk." in resp.data
